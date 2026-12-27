"""L21. Single-case deletions, retaining the full development denominators."""
import numpy as np
from common import PRODUCTS,EXPAND,expired,save
from scorecard import parents,read,table
from windows.early_score import load
from vision.analyze import reduce


def main():
    study,=parents()
    low=read(study)["source"]
    index=read(study)["index"]
    rows=[]; products=[]
    for p in PRODUCTS+EXPAND:
        expired()
        _,base,h,g,x,masks,c=load(index[p])
        old=read(low,p+".json")
        assert c["ids"]==old["ids"]
        n=len(base)
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]]
        mask=masks["heat"][:n]
        r=reduce(x["8"][:n],6)
        outside=np.where(mask,-np.inf,x["8"][:n]).max(1)
        outputs=[]
        for removed in range(-1,16):
            fit=np.flatnonzero(np.arange(16)!=removed)
            def calibrated(layer,arr):
                q1,q2,q3=np.percentile(reduce(x[layer][fit],2),[25,50,75])
                assert q3>q1
                return (arr[:n].astype(float)-q2)/(q3-q1)
            heat=np.where(mask,calibrated("23",x["delta.23"]),calibrated("8",x["8"]))
            z=reduce(heat,6)
            route=(r<=np.median(r[fit]))&(outside<=np.percentile(outside[fit],75))
            late=z>z[fit].max()
            trial=np.where(route,r>r[fit].max(),late)
            assert not (trial&~late).any()
            if removed==-1:
                assert np.array_equal(z,np.array(old["raw"])[:n,1])
                assert np.array_equal(route,np.array(old["presets"]["dual"]["actions"][:n])==0)
                assert np.array_equal(trial,late)
                reference=dict(alerts=late,route=route,peak=np.argmax(z[:16]))
                continue
            q=dict(product=p,removed=removed,peak=removed==int(reference["peak"]),n=n-16,
                   stop=int(route[16:].sum()),route_changes=int((route!=reference["route"])[16:].sum()),
                   local_changes=int((late!=reference["alerts"])[16:].sum()),
                   alerts=int((trial!=late)[16:].sum()),lost=int((late&~trial)[tiny].sum()),
                   tp_lost=int((late&~trial)[pos].sum()),fp_removed=int((late&~trial)[neg].sum()),
                   local_micro=int(late[tiny].sum()),local_fp=int(late[neg].sum()))
            outputs.append(q)
        rows.extend(outputs)
        products.append(dict(product=p,deletions=len(outputs),lost_any=sum(q["lost"]>0 for q in outputs),
                             peak_lost=sum(q["lost"] for q in outputs if q["peak"]),
                             changed=sum(q["alerts"]>0 for q in outputs),max_lost=max(q["lost"] for q in outputs),
                             local_min=min(q["local_micro"] for q in outputs),local_max=max(q["local_micro"] for q in outputs)))
    total=[]
    for label,f in (("all",lambda x:True),("peak",lambda x:x["peak"]),("others",lambda x:not x["peak"])):
        group=[q for q in rows if f(q)]
        total.append(dict(selection=label,n=len(group),stop_changed=sum(r["route_changes"]>0 for r in group),
                          local_changed=sum(r["local_changes"]>0 for r in group),
                          altered=sum(r["alerts"]>0 for r in group),lost_any=sum(r["lost"]>0 for r in group),
                          lost_total=sum(r["lost"] for r in group),max_lost=max(r["lost"] for r in group)))
    table("all.csv",total)
    table("products.csv",products)
    table("checks.csv",rows)
    save("summary.json",dict(source=study,counts=total))


if __name__=="__main__":
    main()
