"""DINO40a3. Hold all observations fixed; change reference membership and partition order."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from ensemblebank.field import aggregate,weights
from peakspace.peaks import select
from reservoir.screen import panel
from scorecard import parents,read,table
from smalltower.pairs import summarize

R=32
SEED=40342

def per(job):
    source,old,p=job
    rows,h,g,meta,cube=panel(source,p)
    n=meta["side"]//14
    vals=np.ascontiguousarray(cube[64:].transpose(0,2,1))
    result=[]
    rng=np.random.default_rng(SEED+P.index(p))
    order=np.stack([np.arange(64)]+[rng.permutation(64) for _ in range(R)])
    with np.load(parent_file(old,f'{p}.{meta["side"]}.npz')) as f:
        prev={k[:-4]:f[k] for k in f.files if k.endswith(".raw")}
        np.testing.assert_array_equal(f["refs"],meta["refs"])
        np.testing.assert_array_equal(f["ids"],meta["ids"])
    base=prev["64.min"]
    def report(k,bank,arms):
        for name,v in arms.items():
            if k==0:
                np.testing.assert_allclose(v,prev[bank+"."+name],rtol=1.e-12,atol=1.e-12)
            a,_,_,_=summarize(standard(v),g,rows)
            if name=="min":
                ref=a
            a.update(delta_m14=a["m14"]-ref["m14"],delta_roc=a["roc05"]-ref["roc05"],
                     micro_change=a["micro"]-ref["micro"],fp_change=a["fp"]-ref["fp"],
                     delta_win=(a["win"]-ref["win"])/len(h))
            result.append(dict(side=meta["side"],draw=k,bank=bank,arm=name,product=p,**a))
    def peak(field):
        return select(field,n,"far32").score
    def both(d,m):
        left,right=d
        post=np.stack([peak(x) for x in d],axis=1)
        return {"map"+str(m):peak((left.astype(float)+right)*.5),
                "post"+str(m):post.mean(1),"zpost"+str(m):standard(post).mean(1)}
    w=weights(32,16)
    for k,o in enumerate(order):
        expired()
        whole=[]
        for i,bank in enumerate(("32a","32b")):
            subset=np.take(vals,o[32*i:32*i+32],axis=2)
            half=[subset[:,:,:16].min(2),subset[:,:,16:].min(2)]
            subset.sort(2)
            mn=np.ascontiguousarray(subset[:,:,0])
            whole.append(mn)
            np.testing.assert_array_equal(mn,np.minimum(*half))
            mean=(mn.astype(float)+subset[:,:,1])*.5
            expect=np.einsum("qji,i->qj",subset,w,optimize=False)
            report(k,bank,dict(min=peak(mn),top2=peak(mean),exp16=peak(expect),**both(half,16)))
        np.testing.assert_array_equal(peak(np.minimum(*whole)),base)
        report(k,"64",dict(min=base,**both(whole,32)))
    print(meta["side"],p,flush=True)
    np.save(OUT/f'{p}.{meta["side"]}.npy',order)
    return result

def diagnostic(rows,scope):
    index=defaultdict(dict)
    for d in rows:
        if d["draw"]==0:continue
        index[d["side"],d.get("product","all"),d["bank"][:2],d["arm"]][d["draw"],d["bank"]]=d
    out=[]
    for (side,p,size,name),items in index.items():
        if name=="min":continue
        def collect(key,arm=name):
            g=index[side,p,size,arm]
            return np.array([g[r][key] for r in sorted(items)])
        for against in (["min","post"+str(int(size)//2)] if name.startswith("map") else ["min"]):
            row=dict(side=side,product=p,bank=size,arm=name,against=against)
            for key in ("m14","roc05","micro","fp","win"):
                v=collect(key)
                x=v-collect(key,against)
                row[key]=v.mean()
                row[key+"_mean"]=x.mean()
                row[key+"_p05"],row[key+"_p50"],row[key+"_p95"]=np.quantile(x,[.05,.5,.95])
                row[key+"_up"]=(x>1e-12).sum()
                row[key+"_down"]=(x<-1e-12).sum()
                if size=="32":
                    row[key+"_both"]=(x.reshape(R,2)>1e-12).all(1).sum()
                    row[key+"_bothloss"]=(x.reshape(R,2)<-1e-12).all(1).sum()
                if p=="all" and key in ("m14","roc05"):
                    y=np.stack([[index[side,q,size,name][r][key]-index[side,q,size,against][r][key]
                                for r in sorted(items)] for q in P],axis=1)
                    np.testing.assert_allclose(y.mean(1),x,atol=1.e-13)
                    row[key+"_loo_avg_min"]=(x.mean()*6-y.mean(0).max())/5
                    row[key+"_loo_count"]=((x*6-y.max(1))>1.e-12).sum()
            row["joint_strict"]=((collect("micro")>collect("micro",against))&
                                 (collect("fp")<=collect("fp",against))).sum()
            out.append(row)
    table(scope+".csv",out)

def main():
    job=parents()[0]
    sources=[read(a)["job"] for a in read(job)["parents"][-2:]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        by=sum(pool.map(per,[(source,job,p) for source in sources for p in P]),[])
    for p in P:
        np.testing.assert_array_equal(np.load(OUT/f"{p}.588.npy"),np.load(OUT/f"{p}.784.npy"))
    total=aggregate(by,("side","draw","bank","arm"))
    table("by.csv",by);table("trials.csv",total)
    diagnostic(by+total,"paired")
    save("summary.json",dict(parent=job,sources=sources,seed=SEED,R=R,products=P,
        audit="Original order reproduced. All min64 raw scores identical. draw=0 excluded from paired summaries."))
if __name__=="__main__":main()
