"""W05. Conditional paired upper-tail overlap and normal-only spatial diagnostics."""
import datetime
from math import comb
import numpy as np
from common import EXPAND,expired,save,product_rows
from scorecard import parents,table,read
from stability.repeat import SPEC,original
from stability.repeat_score import trio,rank
from vision.analyze import reduce


def paired_null(a,b,fit=32):
    # For a shared random labeling of scored normal items, FP counts are lengths of
    # contiguous top-of-ranking dev prefixes. The intersection is known given both lengths.
    n=len(a)
    m=n-fit
    assert len(set(a))==len(set(b))==n
    def prefix(x):
        out=[0]
        for j in np.argsort(-x):
            out.append(out[-1]|(1<<int(j)))
        return out[:m+2]
    aa,bb=prefix(a),prefix(b)
    den=comb(n,fit)
    q=np.array([[comb(n-bin(u|v).count("1"),fit) for v in bb] for u in aa],dtype=object)
    pmf=q[:-1,:-1]-q[1:,:-1]-q[:-1,1:]+q[1:,1:]
    assert pmf.min()>=0 and pmf.sum()==den
    overlap=np.array([[bin(u&v).count("1") for v in bb[:-1]] for u in aa[:-1]])
    ia=a>a[:fit].max()
    ib=b>b[:fit].max()
    x,y,z=int(ia.sum()),int(ib.sum()),int((ia&ib).sum())
    assert overlap[x,y]==z
    p=pmf[overlap>=z].sum()/den
    return dict(dev=m,train=fit,fp3=x,fp7=y,both=z,prob3=q[x,0]/den,prob7=q[0,y]/den,
                expected_both=(overlap*pmf).sum()/den,prob_both=p,p_four=min(1.,4*p)),(ia&ib)[fit:]


def overlap(x,y,indices):
    if not len(indices):
        return dict(own=None,other=None,own_common=None,other_common=None,peak_share3=None,peak_share7=None)
    first=x[indices]
    second=y[indices]
    match=(first[:,None,:,None]==second[None,:,None,:]).sum((2,3))
    n=len(first)
    def stats(a):
        on=np.trace(a)
        return float(on/n),float((a.sum()-on)/(n*(n-1))) if n>1 else None
    own,other=stats(match)
    u,v=stats(match>0)
    share=lambda a:float(np.bincount(a.flatten()).max()/n)
    return dict(own=own,other=other,own_common=u,other_common=v,peak_share3=share(first),peak_share7=share(second))


def sequence(p,high):
    rows=product_rows(p,"extension",roles=("dev",))["dev"]
    rows=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]+original(p)+[x for x in rows if not x["label"]]
    dt=[datetime.datetime.strptime(r["source_id"][-18:-4],"%Y%m%d%H%M%S") for r in rows]
    order=np.array(sorted(range(len(rows)),key=lambda i:(dt[i],rows[i]["id"])))
    test=order>=32
    n=len(rows)-32
    switches=int((test[1:]!=test[:-1]).sum())
    exact=sum(float(t>f)+.5*(t==f) for t in dt[32:] for f in dt[:32])/(32*n)
    q=high[order[test]-32]
    c=int((q[1:]&q[:-1]).sum())
    m=int(q.sum())
    return dict(unique_second=len(set(dt)),normal=len(rows),switches=switches,
                expected_switches=2*32*n/(32+n),dev_later=exact,shared_adjacent=c,
                expected_adjacent=m*(m-1)/n)


def main():
    w04,a,b=parents()
    assert read(w04)["h03_exact"]
    result=[];positions=[];shape=[]
    for p in EXPAND:
        for side in SPEC:
            expired()
            arrays=[]
            for run,model in ((a,"3B"),(b,"7B")):
                old,now,g=trio(run,model,p,side)
                arrays.append(np.r_[now[:16],old,now[g["neg"]]])
            x,y=arrays
            k=2 if side==392 else 6
            indices=[np.argsort(-v,axis=1,kind="stable")[:,:k] for v in arrays]
            scores=[reduce(v,k) for v in arrays]
            test,common=paired_null(*scores)
            result.append(dict(product=p,side=side,k=k,**test,**sequence(p,common)))
            for key,ix in (("train",np.arange(32)),("dev",32+np.arange(len(common))),
                           ("shared",32+np.flatnonzero(common)),("remaining",32+np.flatnonzero(~common))):
                positions.append(dict(product=p,side=side,k=k,group=key,n=len(ix),**overlap(*indices,ix)))
            for model,v,score in zip(("3B","7B"),arrays,scores,strict=True):
                median=np.median(v,axis=1)
                high=np.quantile(v,.9,axis=1)
                for name,score0 in (("median",median),("p90",high),("peak",score),("peak_minus_median",score-median)):
                    fit,dev=score0[:32],score0[32:]
                    shared=dev[common]
                    low=dev[~common]
                    shape.append(dict(product=p,side=side,tower=model,stat=name,dev_over_train=rank(dev,fit),
                        shared_over_remaining=rank(shared,low) if len(shared) and len(low) else None,
                        train_median=float(np.median(fit)),dev_median=float(np.median(dev)),
                        shared_median=float(np.median(shared)) if len(shared) else None,
                        remaining_median=float(np.median(low)) if len(low) else None))
    table("tail.csv",result)
    table("overlap.csv",positions)
    table("shape.csv",shape)
    save("summary.json",dict(products=result,scope="32 official train normals vs dev normals, development-only",
         note="Towers score the same items; paired exchange labels within product. Timestamps used for post hoc audit only."))


if __name__=="__main__":
    main()
