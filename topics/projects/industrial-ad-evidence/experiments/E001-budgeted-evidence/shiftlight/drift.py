"""D45b. Scene-controlled illumination and spatial overlap, no threshold search."""
from collections import defaultdict
import numpy as np
from common import expired,save
from crossdata.records import CATS,V03,LOCK
from scorecard import parents,table,read
from shiftlight.score import load,gates,lighting


def paired_distance(a,b,n,height,width):
    """Mean of the two distances under minimum-total-cost pairing, in area-normalized units."""
    sy,sx=height/n,width/n
    left=np.stack(np.divmod(a,n),2)*[sy,sx]
    right=np.stack(np.divmod(b,n),2)*[sy,sx]
    return np.minimum(*[np.linalg.norm(left-u,axis=2).mean(1)
                        for u in (right,right[:,::-1])])*1024/np.sqrt(height*width)


def signals(d):
    p=d["reg"];m=np.arange(len(p))
    x=d["b3"].astype(float)
    maxes=x.max(1)
    scale=maxes[:16].std()
    z=(maxes[16:]-maxes[:16].mean())/scale
    score=x[16:]
    top=score.argmax(1)
    plans,_=gates(d)
    on=plans["gate"]
    l=d["light"]
    change=np.abs(l-l[p])
    mean=l.mean(1)
    dims=int(d["height"]),int(d["width"])
    result=dict(luma=mean,delta_luma=mean-mean[p],abs_luma=abs(mean-mean[p]),cell_luma=change.mean(1),
        b3=z,delta_b3=z-z[p],b3_center=np.median(score,axis=1),
        background_shift=(np.median(score,axis=1)-np.median(score[p],axis=1))/scale,
        max_shift=paired_distance(top[:,None],top[p,None],28,*dims),
        same_top=top==top[p],extra=on,raised=on&~on[p],lowered=~on&on[p],
        size_count=98+294*on)
    sizes=np.maximum(1,d["size"])
    last=d["b12.ix"]
    cell=last//112*28+last%56//2
    for k in (98,392):
        key="live"+str(k)
        sel=d[key+".keep"]
        old=sel[p]
        assert np.array_equal(old,d["locked"+str(k)+".keep"])
        cover=d[key+".fine"]/sizes
        assert np.all((cover>=0)&(cover<=1))
        hot=np.argsort(-change,axis=1,kind="stable")[:,:k]
        res=dict(retained=(sel&old).sum(1)/k,peaks=sel[m[:,None],cell].all(1),
                 hottest=np.where(np.any(change!=0,axis=1),sel[m[:,None],hot].mean(1),np.nan),
                 fine=cover[:,0],fine_ref=cover[:,1],
                 locked_ref=d[f"locked{k}.fine"][:,1]/sizes[:,1],
                 reverse=d[f"reverse{k}.fine"][:,0]/sizes[:,0])
        for name,v in res.items():
            result[name+str(k)]=v
    for arm in ("b12","b11","live98","live392","gate","fixed"):
        if arm in ("gate","fixed"):
            a=on if arm=="gate" else on[p]
            which=lambda v: np.where(a[:,None],d["live392."+v],d["live98."+v])
            sites=which("point")
            flag=np.where(a,*[d[f"live{k}.score"][16:]>d[f"live{k}.score"][:16].max() for k in (392,98)])
        else:
            sites=d[arm+".point"]
            s=d[arm+".score"]
            flag=s[16:]>s[:16].max()
        result[arm+"_travel"]=paired_distance(sites,sites[p],840,*dims)
        result[arm+"_change"]=flag!=flag[p]
        result[arm+"_alert"]=flag
    return result


def main():
    v03,job=parents()[:2]
    assert v03==V03 and read(job)["manifest"]==LOCK
    allrows=[];units=[];by=[];summary=defaultdict(list)
    for p in CATS:
        expired()
        d=load(job,p)
        stats=signals(d)
        assert np.allclose(stats["locked_ref98"],stats["fine98"][d["reg"]])
        assert np.allclose(stats["locked_ref392"],stats["fine392"][d["reg"]])
        for i,uid in enumerate(d["ids"]):
            allrows.append(dict(id=uid,product=p,regular=d["ids"][d["reg"][i]],light=d["lights"][i],
                                y=d["y"][i],tiny=d["tiny"][i],**{k:v[i] for k,v in stats.items()}))
        masks=dict(all=np.ones(len(d["y"]),bool),tiny=d["tiny"],normal=~d["y"],other=d["y"]&~d["tiny"])
        fields=tuple(stats)
        for group,ok in masks.items():
            if not ok.any():
                continue
            for light,ix in lighting(d):
                t=ix[ok[ix]]
                row=dict(product=p,light=light,group=group,n=len(t))
                for k in fields:
                    vals=stats[k][t]
                    row[k]=float(vals.mean()) if np.isfinite(vals).all() else ""
                units.append(row)
            for cond,ix in (("regular",d["take"][:,:1]),("shifted",d["take"][:,1:])):
                j=ix[ok[ix[:,0]]]
                mean={k:stats[k][j].mean(1) for k in fields}
                by.append(dict(product=p,group=group,condition=cond,n=len(j),
                               **{k:(v.mean() if np.isfinite(v).all() else "") for k,v in mean.items()}))
                summary[group,cond].append(mean)
    rows=[]
    for (group,cond),parts in summary.items():
        n=sum(len(x["extra"]) for x in parts)
        out=dict(group=group,condition=cond,n=n)
        for k in fields:
            vals=np.concatenate([x[k] for x in parts])
            out[k]=vals.mean() if np.isfinite(vals).all() else ""
        rows.append(out)
    for name,items in dict(drift=rows,products=by,exposures=units,records=allrows).items():
        table(name+".csv",items)
    save("summary.json",dict(manifest=LOCK,source=job,n=len(allrows),fields=fields,
        note="Mean per scene. Cell brightness after 784 bicubic. Travel uses lower cost pairing."))


if __name__=="__main__":
    main()
