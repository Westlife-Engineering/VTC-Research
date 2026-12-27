"""D32d. Queue feedback with a single predeclared directional admission strip."""
import sys
import numpy as np
from common import OUT,expired,parent_file,save
from flow.simulate import P,fifo
from scorecard import parents,read,table
from congestion.schedule import BASE,LOW,RESERVE,causal
from congestion.replay import measures,report,STREAMS

OPTIONS=("feedback","keepAbove","keepBelow","half","strict","empirical")
GAP=14.
L=50.
STRIP=8.


def empirical(d):
    need=d["required"]
    h=d[BASE+".ms"]
    q=d[LOW+".ms"]
    return np.where(need,q,h).max(),h[need].max()


def clocks(freeze,audit=None):
    with np.load(parent_file(freeze,"service.npz")) as f:
        raw={k:f[k] for k in f}
    if audit is None:
        return {"C17":raw}
    out={}
    with np.load(parent_file(audit,"templates.npz")) as f:
        for phase in ("pre","post"):
            d=raw.copy()
            d[BASE+".ms"]=f[phase+".noFeedback"]
            d[LOW+".ms"]=f[phase+".first"]
            out[phase]=d
    return out


def choose(d,noise,cap):
    need=d["required"]
    above=d["first"]
    yes=np.ones_like(need)
    prefs=np.stack((yes,above,~above,noise<.5,~yes,yes))
    hold=np.full((len(prefs),1),RESERVE)
    hold[-1]=cap
    n,m=need.shape
    current=np.zeros((len(prefs),n))
    result=np.zeros_like(prefs)
    fast=d[LOW+".ms"];full=d[BASE+".ms"]
    for i in range(m):
        admit=(current<=L-hold)&((current<=L-RESERVE-STRIP)|prefs[:,:,i])
        result[:,:,i]=need[:,i]&admit
        cost=np.where(need[:,i]&~admit,fast[:,i],full[:,i])
        current=np.maximum(0.,current+cost-GAP)
    control=causal(full,fast,need,GAP,L)[0]
    assert np.array_equal(result[0],control)
    return result


def main():
    frozen=parents()[0]
    extra=parents()[1] if "actual" in sys.argv else None
    sources=clocks(frozen,extra)
    pieces=[];by=[];dist=[];limits={}
    with np.load(parent_file(read(frozen)["seq"],"orders.npz")) as f:
        for tag,raw in sources.items():
            low,high=empirical(raw)
            limits[tag]=[float(low),float(high)]
            for j,stream in enumerate(STREAMS):
                expired()
                ix=f[stream]
                noise=np.random.default_rng(320400+j).random(ix.shape)
                d={k:v[ix] for k,v in raw.items()}
                outcomes={}
                for k,paid in zip(OPTIONS,choose(d,noise,high),strict=True):
                    drop=d["required"]&~paid
                    svc=np.where(drop,d[LOW+".ms"],d[BASE+".ms"])
                    result=np.where(drop,d["first"],d[BASE+".flag"])
                    waits,final=fifo(svc,np.full(len(ix),GAP))
                    if k=="empirical" and low<=GAP:
                        assert np.all(final<=L+1.e-8)
                    key=dict(clock=tag,stream=stream,arm=k)
                    def stats(mask):
                        return measures(svc,paid,drop,result,waits,final,d,L,mask)
                    v=stats(np.ones_like(ix,bool))
                    if tag!="C17":
                        # The first branch here uses the actual fallback, even on a changed alarm.
                        v["mismatch"]=np.zeros(len(ix),int)
                    outcomes[k]=v
                    strip=d["required"]&(waits>L-RESERVE-STRIP)&(waits<=L-RESERVE)
                    pieces.append(dict(**key,**report(v),strip=strip.sum(1).mean(),strip_paid=(strip&paid).sum(1).mean(),
                          high_over=((svc>RESERVE)&paid).sum(1).mean(),low_over=((svc>GAP)&~paid).sum(1).mean(),
                          max_wait=waits.max(),max_response=final.max()))
                    for p,name in enumerate(P):
                        v=stats(d["product"]==p)
                        if tag!="C17":
                            v["mismatch"]=np.zeros(len(ix),int)
                        by.append(dict(**key,product=name,**report(v)))
                for k,v in outcomes.items():
                    for i in range(len(ix)):
                        item={key:v[key][i] for key in ("paid","on_time","fp","tiny_hit","tiny_loss","tiny_gain","late","p95","mean")}
                        diff={"delta_"+key:val-outcomes["feedback"][key][i] for key,val in item.items()}
                        dist.append(dict(clock=tag,stream=stream,arm=k,rep=i,**item,**diff))
                print(tag,stream,len(pieces),flush=True)
    table("summary.csv",pieces)
    table("by.csv",by)
    table("rep.csv",dist)
    save("summary.json",dict(source=frozen,audit=extra,n=len(pieces),limits=limits,seed=320400,strip=STRIP))
if __name__=="__main__":
    main()
