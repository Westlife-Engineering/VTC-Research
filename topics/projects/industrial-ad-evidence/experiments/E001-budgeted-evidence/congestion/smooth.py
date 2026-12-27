"""D32g. Can temporal regularity explain gains over equal-quota randomization?"""
import sys
import numpy as np
from flow.simulate import P,fifo
from common import expired,save,parent_file
from scorecard import parents,read,table
from congestion.replay import measures,report,STREAMS,SEED
from congestion.schedule import BASE,LOW,causal,match
from congestion.adjacent import rebuild
from congestion.direction import clocks


def slots(allowed,need,p):
    """Use the entire future action sequence for diagnostics only."""
    results=np.zeros((4,*allowed.shape),bool)
    for i,row in enumerate(p):
        for product in range(6):
            where=np.flatnonzero(row==product)
            local=np.flatnonzero(need[i,where])
            eligible=where[local]
            picks=allowed[i,eligible]
            k=len(local)
            m=picks.sum()
            if not m:
                continue
            j=np.arange(m)
            # Midpoints of m periods. Count all arrivals of this product.
            targets=(2*j+1)*len(where)//(2*m)
            raw=np.searchsorted(local,targets)
            # Strictly increasing, reserving one candidate for each later job.
            ranks=j+np.minimum(np.maximum.accumulate(raw-j),k-m)
            assert np.all(np.diff(ranks)>0) and ranks[0]>=0 and ranks[-1]<k
            results[0,i,eligible[ranks]]=True
            results[1,i,eligible[(2*j+1)*k//(2*m)]]=True
            results[2,i,eligible]=np.roll(picks,1)
            results[3,i,eligible]=np.roll(picks,k//2)
            assert np.all(results[:,i,eligible].sum(1)==m)
    assert np.all(~results|need)
    return results


def main():
    src=parents()
    frozen=src[0]
    sources=clocks(frozen,src[1] if "actual" in sys.argv else None)
    if "actual" not in sys.argv:
        sources["D26"]=rebuild(src[1],src[2],frozen)
    summary=[];rep=[];by=[]
    with np.load(parent_file(read(frozen)["seq"],"orders.npz")) as file:
        for tag,bank in sources.items():
            for j,stream in enumerate(STREAMS):
                expired()
                ix=file[stream]
                d={k:v[ix] for k,v in bank.items()}
                full,short,need=d[BASE+".ms"],d[LOW+".ms"],d["required"]
                rng=np.random.default_rng(SEED+j).random(ix.shape)
                for gap in (12.,14.):
                    paid,_=causal(full,short,need,gap,50.)
                    rnd=match(paid,need,d["product"],rng)
                    opts=slots(paid,need,d["product"])
                    for name,actions in zip(("feedback","shuffle","arrivals","eligible","next","half"),(paid,rnd,*opts),strict=True):
                        key=dict(clock=tag,stream=stream,gap=gap,arm=name)
                        dropped=need&~actions
                        service=np.where(dropped,short,full)
                        wait,response=fifo(service,np.full(len(ix),gap))
                        alarm=np.where(dropped,d["first"],d[BASE+".flag"])
                        def count(mask):
                            v=measures(service,actions,dropped,alarm,wait,response,d,50.,mask)
                            v["changed"]=((actions!=paid)&mask).sum(1)
                            v["legacy_flag_diff"]=v.pop("mismatch")
                            return v
                        v=count(np.ones_like(ix,bool))
                        summary.append(dict(**key,**report(v)))
                        for i in range(len(ix)):
                            rep.append(dict(**key,rep=i,**{k:z[i] for k,z in v.items()}))
                        if stream=="one_1000":
                            for p,product in enumerate(P):
                                by.append(dict(**key,product=product,**report(count(d["product"]==p))))
                print(tag,stream,len(summary),flush=True)
    table("summary.csv",summary)
    table("by.csv",by)
    table("rep.csv",rep)
    save("summary.json",dict(source=frozen,clocks=list(sources),n=len(summary)))
if __name__=="__main__":
    main()
