"""S02. Continuous mass and compact support on a piecewise-constant cell map.

A sliding rectangle has a bilinear integral between consecutive events at
which an edge passes a cell boundary. A maximum exists at a pair of events.
The square is in normalized source-image coordinates; no query label or mask
is needed to score a map or choose its location.
"""
from functools import lru_cache
import math
import numpy as np
from common import expired,save
from contrast.lm_score import analyze
from contrast.score import P
from evidence.verify import mask_cells,mask_pixels
from scale.score import alerts,load,D,S
from scorecard import dump_metrics,metric,parents,read,table
from vision.analyze import reduce

AREAS=(.0025,.01,.03)


@lru_cache(None)
def window(g,area):
    width=g*math.sqrt(area)
    bounds=np.arange(g+1)
    starts=np.unique(np.round(np.clip(np.r_[bounds,bounds-width],0,g-width),12))
    left=np.maximum(starts[:,None],bounds[None,:-1])
    right=np.minimum(starts[:,None]+width,bounds[None,1:])
    weight=np.maximum(right-left,0)/width
    assert abs(weight.sum(1)-1).max()<1e-10
    return starts/g,weight


def top(x,mass):
    """Mean over exactly mass cells. A fractional last cell is uniformly thinned."""
    assert 0<mass<=x.shape[1]
    n=int(np.ceil(mass))
    loc=np.argsort(-x,axis=1,kind="stable")[:,:n]
    weights=np.ones(n,dtype=float)
    weights[-1]=mass-n+1
    z=(np.take_along_axis(x,loc,axis=1)@weights)/mass
    return z,loc,weights


def compact(x,g,area):
    ticks,w=window(g,area)
    boxes=w@x.reshape(-1,g,g).astype(float)@w.T
    flat=boxes.reshape(len(x),-1)
    i=np.argmax(flat,axis=1)
    y0=ticks[i//len(ticks)]
    x0=ticks[i%len(ticks)]
    return flat[np.arange(len(x)),i],y0,x0


def coverage(pos_rows,top_y,top_x,width):
    values=[]
    for r,a,b in zip(pos_rows,top_y,top_x,strict=True):
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        cy=(y+.5)/1024
        cx=(x+.5)/1024
        values.append(((cy>=a)&(cy<a+width)&(cx>=b)&(cx<b+width)).mean())
    return np.asarray(values)


def measures(x,g,rows,pos,counts):
    for k in (1,2,6):
        z,loc,w=top(x,k)
        assert np.allclose(z,reduce(x,k),rtol=0,atol=1e-12)
        value=np.take_along_axis(counts,loc[pos],axis=1)@w/counts.sum(1)
        yield f"k{k}",k/(g*g),z,value
    for area in AREAS:
        label=str(int(area*10000))
        z,loc,w=top(x,g*g*area)
        value=np.take_along_axis(counts,loc[pos],axis=1)@w/counts.sum(1)
        yield "free"+label,area,z,value
        opt,y0,x0=compact(x,g,area)
        assert (opt<=z+1e-10).all()
        value=coverage(rows,y0[pos],x0[pos],math.sqrt(area))
        yield "square"+label,area,opt,value


def main():
    root=parents()[0]
    src=read(root)["index"]
    output=[];diffs=[]
    for model in ("3B","7B"):
        for p in P:
            expired()
            vectors={}
            for side in S:
                m,b,q,rows,h,g,x=load(src[p][model][str(side)])
                assert (m,b,q)==(model,side,p)
                pos,neg=g["pos"],g["neg"]
                subset=g["tiny"][pos]
                t=pos[subset]
                gr=side//28
                pr=[rows[i] for i in pos]
                counts=mask_cells(pr,gr)
                for ix,depth in enumerate(D):
                    for source in ([392,672] if side==672 else [392]):
                        a=S.index(source)
                        mat=x[:,a,a,ix,1]
                        for key,area,z,cov in measures(mat,gr,pr,pos,counts):
                            rec=analyze(z,g,len(rows))
                            beats=z[t,None]>z[neg]
                            w=alerts(beats,14)
                            id_=f"{model}.b{depth}.g{side}.src{source}.{key}"
                            vals=dict(arm=id_,model=model,side=side,source=source,depth=depth,readout=key,
                                      product=p,area=area,**rec,m14=w.mean(),tiny_cov=cov[subset].mean(),
                                      m14_cov=(w*cov[subset]).mean(),tiny_positive_cover=int((cov[subset]>0).sum()),
                                      m14_covered=(w*(cov[subset]>0)).mean())
                            output.append(vals)
                            vectors[depth,side,source,key]=(z,cov[subset],beats,vals)
            for depth in D:
                for method in ("k1","k2","k6","free25","free100","free300","square25","square100","square300"):
                    pairs=[("total",(392,392,method),(672,672,method)),
                           ("grid",(392,392,method),(672,392,method)),
                           ("detail",(672,392,method),(672,672,method))]
                    if method.startswith("square"):
                        f=method.replace("square","free")
                        pairs += [(f"compact{a}",(a,a,f),(a,a,method)) for a in S]
                    for tag,u,v in pairs:
                        old,c0,b0,r0=vectors[(depth,*u)]
                        new,c1,b1,r1=vectors[(depth,*v)]
                        a=old>max(old[:16]);b=new>max(new[:16])
                        joint=alerts(b0&b1,14)
                        inc=(alerts(b1,14)-joint)
                        dec=(alerts(b0,14)-joint)
                        d=dict(model=model,product=p,depth=depth,key=method,comparison=tag,
                               up=int((b[t]&~a[t]).sum()),down=int((~b[t]&a[t]).sum()),
                               fp_up=int((b[neg]&~a[neg]).sum()),fp_down=int((~b[neg]&a[neg]).sum()),
                               m14_up=inc.sum(),m14_down=dec.sum(),
                               hit_up=int(((c1>0)&(c0==0)).sum()),hit_down=int(((c0>0)&(c1==0)).sum()))
                        for col in ("m14","m14_cov","tiny_cov","auc_all","tiny_roc05","win"):
                            d["delta_"+col]=r1[col]-r0[col]
                        diffs.append(d)
    totals=[];effects=[];metrics=[]
    for key in dict.fromkeys(r["arm"] for r in output):
        group=[r for r in output if r["arm"]==key]
        assert len(group)==6
        d={k:group[0][k] for k in "arm model depth side source readout area".split()}
        for k in "micro fp tp win tie tiny_positive_cover".split():
            d[k]=sum(q[k] for q in group)
        for k in "m14 m14_cov tiny_cov m14_covered auc_all tiny_roc05".split():
            d[k]=np.mean([q[k] for q in group])
        totals.append(d)
    keys=("model","depth","key","comparison")
    for meta in dict.fromkeys(tuple(d[k] for k in keys) for d in diffs):
        q=[r for r in diffs if tuple(r[k] for k in keys)==meta]
        assert len(q)==6
        d=dict(zip(keys,meta))
        for k in "up down fp_up fp_down m14_up m14_down hit_up hit_down delta_win".split():
            d[k]=sum(r[k] for r in q)
        for k in "delta_m14 delta_tiny_roc05 delta_auc_all delta_tiny_cov delta_m14_cov".split():
            v=np.array([r[k] for r in q])
            d[k]=v.mean()
            if k=="delta_m14":
                d["drop_low"]=min((v.sum()-v)/5)
                d["drop_high"]=max((v.sum()-v)/5)
        effects.append(d)
        if d["depth"]==20 and d["comparison"]=="total":
            print(meta[0],meta[2],*(round(d[k],4) for k in "delta_m14 drop_low drop_high delta_tiny_roc05 delta_auc_all delta_m14_cov".split()))
            metrics.append(metric("S02","six-dev",meta[0]+"."+meta[2],"delta_m14",d["delta_m14"],"fraction","effects.csv"))
    table("macro.csv",totals)
    table("effects.csv",effects)
    table("product.csv",output)
    table("changes.csv",diffs)
    dump_metrics(metrics)
    save("summary.json",dict(root=root,areas=AREAS,taps=D,n=506,
                             top="Exact mean over arbitrary support. Uniform thinning in final fractional cell.",
                             compact="Maximum-integral square via grid crossing events. GT projected by pixel centers.",
                             caution="Positive cover for a fractional cell is support, not fractional overlap probability.",
                             m14="Expected strict detection versus max of 14 dev negatives without replacement."))


if __name__=="__main__":
    main()
