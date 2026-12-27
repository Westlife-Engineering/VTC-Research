"""D32e. Choose the complete service before inspecting any pixel."""
import sys
import numpy as np
from common import save,parent_file,expired
from scorecard import read,parents,table
from flow.simulate import fifo,P
from congestion.replay import measures,report,STREAMS
from congestion.schedule import BASE,LOW,causal,match

FIX="588b12.old.all"
LIMIT=50.
RESERVE=24.


def assign(full,fixed,gap):
    wait=np.zeros_like(full)
    for i in range(full.shape[1]-1):
        chosen=np.where(wait[:,i]>LIMIT-RESERVE,fixed[:,i],full[:,i])
        wait[:,i+1]=np.maximum(0.,wait[:,i]+chosen-gap)
    return wait>LIMIT-RESERVE,wait


def propose(d,gap,noise):
    required=d["required"]
    full=d[BASE+".ms"];fixed=d[FIX+".ms"];low=d[LOW+".ms"]
    use,history=assign(full,fixed,gap)
    shuffle=match(use,np.ones_like(use),d["product"],noise)
    accepted,_=causal(full,low,required,gap,LIMIT)
    never=np.zeros_like(use)
    for arm,ix in (("adaptive",never),("fixed",~never),("before",use),("permute",shuffle),("after",never)):
        skipped=required&~accepted if arm=="after" else never
        pred=np.where(ix,d[FIX+".flag"],np.where(skipped,d["first"],d[BASE+".flag"]))
        call=~ix&~skipped&required
        svc=np.where(ix,fixed,np.where(skipped,low,full))
        wait,resp=fifo(svc,np.full(len(use),gap))
        if arm=="before":
            np.testing.assert_allclose(wait,history,atol=1.e-7,rtol=0)
        yield arm,ix,(svc,call,skipped,pred,wait,resp)


def main():
    freeze=parents()[0]
    audit=parents()[1] if "actual" in sys.argv else None
    with np.load(parent_file(freeze,"service.npz")) as f:
        src={k:f[k] for k in f}
    if audit is not None:
        with np.load(parent_file(audit,"templates.npz")) as f:
            sources={tag:{**src,**{k+".ms":f[tag+"."+m] for k,m in ((FIX,FIX),(BASE,"noFeedback"),(LOW,"first"))}}
                      for tag in ("pre","post")}
    else:
        sources={"C17":src}
    summary=[];by=[];raw=[]
    with np.load(parent_file(read(freeze)["seq"],"orders.npz")) as z:
        for tag,bank in sources.items():
            for j,stream in enumerate(STREAMS):
                expired()
                ids=z[stream]
                noise=np.random.default_rng(321700+j).random(ids.shape)
                d={k:a[ids] for k,a in bank.items()}
                for gap in (14.,12.,16.):
                    for arm,pick,out in propose(d,gap,noise):
                        header=dict(clock=tag,stream=stream,gap=gap,arm=arm)
                        def count(sel):
                            r=measures(*out,d,LIMIT,sel)
                            r["fixed"]=(sel&pick).sum(1)
                            r["fixed_called"]=(sel&pick&d["required"]).sum(1)
                            r["legacy_flag_diff"]=r.pop("mismatch")
                            r["called_or_fixed"]=r["fixed"]+r["paid"]
                            return r
                        v=count(np.ones_like(pick))
                        summary.append(dict(**header,**report(v)))
                        if gap==14.:
                            for p,name in enumerate(P):
                                by.append(dict(**header,product=name,**report(count(d["product"]==p))))
                        for r in range(len(ids)):
                            raw.append(dict(**header,rep=r,**{k:a[r] for k,a in v.items()}))
                print(tag,stream,len(summary),flush=True)
    table("summary.csv",summary)
    table("by.csv",by)
    table("rep.csv",raw)
    save("summary.json",dict(source=freeze,audit=audit,n=len(summary),seed=321700,limit=LIMIT,reserve=RESERVE))

if __name__=="__main__":
    main()
