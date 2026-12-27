"""DINO31d. Decompose CV choice by product, reference and cutoff."""
import csv
from itertools import combinations
import numpy as np
from common import OUT,parent_file,save,expired
from normalchoice.project import P,SIDES,index
from normalchoice.join import PIN,probability
from scorecard import parents,read,table
from peakspace.peaks import select

R=1024
SEED=314231
NAMES=("half","cover","recall","fpr","geo")

def rate(tiny,y,coverage,flags):
    m=flags[:,tiny]
    return np.stack([(m*(coverage>=.5)).mean(1),(m*coverage).mean(1),m.mean(1),
                     flags[:,~y].mean(1),np.broadcast_to((coverage>=.5).mean(),len(m))],1)

def panel(p,e1,views):
    with np.load(parent_file(e1,p+".npz")) as f:
        ids,y,tiny=[f[k] for k in ("ids","positive","tiny")]
    draws=np.random.default_rng(np.random.SeedSequence([SEED,P.index(p)])).random((8,R,56))
    order=draws.argsort(axis=-1,kind="stable")
    moments={};quality={}
    for v in views:
        info=read(read(v)["source"])
        one,two=info["first"],info["last"]
        with np.load(parent_file(v,p+".npz")) as f:
            assert np.array_equal(np.flatnonzero(tiny)+16,f["tiny"])
            for prefix,s in (("lo",one),("hi",two)):
                expired()
                source=read(e1)["cubes"][str(s)]
                meta=read(source,p+".json")
                assert meta["ids"][:16+len(y)]==[*ids[:16],*ids[72:]] and meta["refs"][8:]==list(ids[16:72])
                cube=np.load(parent_file(source,p+".npy"),mmap_mode="r",allow_pickle=False)
                cov=[f[f"{prefix}.8x{b}.VH"][:,1]/f["sizes"] for b in range(8)]
                data={}
                results={}
                for b in range(8):
                    ix=np.r_[0:8*b,8*b+8:80+len(y)]
                    assert not np.isin(ix,np.arange(8*b,8*b+8)).any()
                    v0=cube[ix,8*b:8*b+8].min(1)
                    score=select(v0,s//14,"far32" if s>=588 else "g2").score
                    tr=score[56:72]
                    x=score[72:]
                    unused=score[:56][order[b]]
                    A=unused[:,:16]
                    B=unused[:,16:32]
                    for name,d in (("T",tr[None]),("A",A),("U",score[:56][None])):
                        avg=d.mean(-1);sd=d.std(-1)
                        data.setdefault(name,[]).append(np.stack([sd/avg,sd,1/avg,d.max(-1)],-1))
                    for cut,flag in (("T",x[None]>tr.max()),("m14",probability(x,x[~y],14)[None]),
                                      ("B",x[None]>B.max(1,keepdims=True)),("A",x[None]>A.max(1,keepdims=True))):
                        results.setdefault(cut,[]).append(rate(tiny,y,cov[b],flag))
                for k,z in data.items(): moments[s,k]=np.stack(z)
                for k,z in results.items(): quality[s,k]=np.stack(z)
    return moments,quality

def analyze(lo,hi,choice,delta,source,method,k,cut,details):
    name=f"{lo}_{hi}"
    args=dict(pair=name,estimate=source,rule=method,k=k,cut=cut)
    # delta: blocks, draws, products, metrics. k/6 same-budget baseline for every draw.
    a=choice-choice.mean(2,keepdims=True)
    gains=a[...,None]*delta
    vals=gains.mean(2)
    g=vals.mean((0,1))
    bygroup=vals.mean(1)
    # Compare original bank matching to the complete set of 7 other-bank matches.
    # Per-bank expected selection uses the mean over replicate draws.
    bar=a.mean(1)
    bar_y=delta.mean(1)
    person=bar.mean(0)[:,None]*bar_y.mean(0)
    pre=bar[...,None]*bar_y
    resample=(gains.mean(1)-pre).mean(0)
    ref=pre.mean(0)-person
    other=((((bar.sum(0)-bar)/7)[:,:,None])*bar_y).mean(0)
    assert np.allclose(person+ref+resample,gains.mean((0,1)),rtol=0,atol=1e-13)
    byprod=gains.mean((0,1))
    for i,p in enumerate(P):
        if method=="cv" and k in (0,3):
            details.append(dict(**args,product=p,selected=choice[:,:,i].mean(),
                gain=bar_y[:,i,0].mean(),own=byprod[i,0]/6,fixed=person[i,0]/6,
                support=ref[i,0]/6,draw=resample[i,0]/6,other=other[i,0]/6,
                fpr=byprod[i,3]/6,recall=byprod[i,2]/6))
    remove=[]
    for i in range(6):
        kept=np.arange(6)!=i
        t=choice[:,:,kept]
        sub=t-t.mean(2,keepdims=True)
        remove.append((sub*delta[:,:,kept,0]).mean())
    return dict(**args,mean_high=choice.sum(2).mean(),**dict(zip(NAMES,g)),
        min_loo=min(remove),max_loo=max(remove),prior=bygroup[0,0],extra=bygroup[1:,0].mean(),
        above=(bygroup[:,0]>1e-12).sum(),fixed=person[:,0].mean(),support=ref[:,0].mean(),
        draw=resample[:,0].mean(),transfer=other[:,0].mean(),
        selected_per_draw_sd=vals[:,:,0].std(1).mean())

def main():
    joined,c2,e1=parents()
    q=read(joined);assert q["allocation"]==PIN and read(c2)["join"]==joined
    data={}
    for p in P:
        data[p]=panel(p,e1,q["views"])
        print(p,flush=True)
    def extract(i):
        return {k:np.stack([data[p][i][k] for p in P],2) for k in data[P[0]][i]}
    pred,results=extract(0),extract(1)
    predkeys=("cv","sd","inverse_mean","max")
    plan=read(q["lock"],"lock.json")
    prev={(r["group"],r["cut"],r["pair"]):float(r["d_half_r"])
          for r in csv.DictReader(parent_file(c2,"choice.csv").open()) if r["rule"]=="spread"}
    by=[];agg=[]
    for lo,hi in combinations(SIDES,2):
        expired()
        for source in ("T","A","U"):
            ratios=pred[lo,source]/pred[hi,source]
            for j,method in enumerate(predkeys):
                x=ratios[:,:,:,j]
                assert np.all(np.isfinite(x)) and (np.diff(np.sort(x,axis=2),axis=2)>0).all()
                ranks=np.argsort(np.argsort(-x,axis=2),axis=2)
                for k in ((0,1,2,3,4,5) if method=="cv" else (3,)):
                    if k:
                        choice=(ranks<k).astype(float)
                    else:
                        choice=np.stack([np.log(x[:,:,i])>np.mean(np.log(np.delete(x,i,axis=2)),axis=2) for i in range(6)],2).astype(float)
                    if source=="T" and method=="cv" and k==3:
                        for b in range(8):
                            selected=plan[f"8x{b}"][f"{lo}_{hi}"]["spread"]
                            assert all(choice[b,0,i]==(index(p) in selected) for i,p in enumerate(P))
                    for cut in ("T","m14","A","B"):
                        if source=="U" and cut in ("A","B"): continue
                        delta=results[hi,cut]-results[lo,cut]
                        if source=="T" and method=="cv" and k==3 and cut in ("T","m14"):
                            check=((choice-.5)*delta[:,:,:,0]).mean(2)[:,0]
                            expected=[prev[f"8x{b}",cut,f"{lo}_{hi}"] for b in range(8)]
                            np.testing.assert_allclose(check,expected,rtol=0,atol=1e-12)
                        agg.append(analyze(lo,hi,choice,delta,source,method,k,cut,by))
    table("decompose.csv",agg);table("product.csv",by)
    table("focus.csv",[r for r in agg if r["rule"]=="cv" and r["k"]==3])
    save("summary.json",dict(joined=joined,old=c2,seed=SEED,replicates=R,
        supports="8 disjoint banks sharing dev queries, T16, all products",
        split="each product and bank independently. A16 first 16 of 56 unused normals. B next 16. U all 56.",
        rule="CV, SD, inverse mean, max. Low divided by high. VH position always from original T16."))
if __name__=="__main__":
    main()
