"""S07. Oracle-only location diagnostics on original, frozen score maps.

Every comparison applies one and the same support mask to the query, its
paired auxiliary and all normal controls. Random masks are the exact mean
over *other tiny positives of the same product*. This cannot be deployed.
"""
from itertools import product
import numpy as np
from common import expired,save
from contrast.score import P
from evidence.verify import mask_cells,mask_pixels
from scale.score import alerts,load
from scorecard import dump_metrics,metric,parents,read,table
from vision.analyze import reduce

RADII=(0,32,96,192)
TAPS=(20,23)


def grow(y,x,n,r):
    """Construct the union of grid cells touched after Chebyshev pixel dilation."""
    def at(ix):
        return (2*ix.clip(0,1023)+1)*n//2048
    a,b,c,d=at(y-r),at(x-r),at(y+r)+1,at(x+r)+1
    z=np.zeros((n+1,n+1),np.int32)
    for iy,ix,s in [(a,b,1),(a,d,-1),(c,b,-1),(c,d,1)]:
        np.add.at(z,(iy,ix),s)
    grid=z.cumsum(0).cumsum(1)[:-1,:-1]
    assert grid.min()>=0 and grid.max()>0
    return (grid>0).ravel()


def support_masks(items,n):
    actual=mask_cells(items,n)>0
    result={}
    for radius in RADII:
        result[radius]=np.stack([grow(*mask_pixels(q["mask_path"],q["mask_sha256"]),n,radius) for q in items])
        assert (result[radius].sum(1)<n*n-6).all()
        if radius==0:
            assert np.array_equal(result[radius],actual)
        else:
            assert not (previous&~result[radius]).any()
        previous=result[radius]
    return result


def evaluate(scores,tiny,neg,visible,hidden):
    # 'scores' is donor mask x all samples. Visible and hidden are aligned.
    def compare(z):
        b=z[:,:,None]>scores[:,None,neg]
        win=np.mean(b+.5*(z[:,:,None]==scores[:,None,neg]),axis=2)
        p=alerts(b.reshape(-1,len(neg)),14).reshape(z.shape)
        return win,p
    roc,m14=compare(scores[:,tiny])
    diff=scores[:,visible]-scores[:,hidden]
    a,b=compare(scores[:,visible])
    c,d=compare(scores[:,hidden])
    pair=np.searchsorted(tiny,visible)
    assert np.array_equal(tiny[pair],visible)
    assert np.array_equal(a,roc[:,pair]) and np.array_equal(b,m14[:,pair])
    series=dict(au=roc,m14=m14,v_au=a,h_au=c,v_m14=b,h_m14=d,
                vh_au=a-c,vh_m14=b-d,win=(diff>0)+.5*(diff==0),margin=diff)
    data={"own":{},"donor":{}}
    for key,t in series.items():
        source=np.arange(len(tiny)) if key in ("au","m14") else pair
        v=t[source,np.arange(t.shape[1])]
        other=(t.sum(0)-v)/(len(tiny)-1)
        data["own"][key]=v.mean()
        data["donor"][key]=other.mean()
    return data


def main():
    s01,s04=parents()[:2]
    index=read(s01)["index"]
    assert read(s04)["source"]==s01
    scores=[];stats=[];nreg=0
    for p,side in product(P,(392,672)):
        masks=None
        n=side//28
        k=2 if side==392 else 6
        for model in ("3B","7B"):
            expired()
            m,s,name,rows,h,g,x=load(index[p][model][str(side)])
            assert (m,s,name)==(model,side,p)
            pos,neg=g["pos"],g["neg"]
            tiny=pos[g["tiny"][pos]]
            assert (np.diff(tiny)>0).all()
            paired=g["tiny"][g["ix"]]
            visible=g["ix"][paired]
            hidden=len(rows)+np.flatnonzero(paired)
            assert all(h[j-len(rows)]["matched_id"]==rows[i]["id"] for i,j in zip(visible,hidden,strict=True))
            if masks is None:
                masks=support_masks([rows[i] for i in tiny],n)
                for radius,z in masks.items():
                    stats.append(dict(product=p,side=side,radius=radius,n=len(tiny),pair_n=len(hidden),
                         min_cells=z.sum(1).min(),max_cells=z.sum(1).max(),mean_cells=z.sum(1).mean(),
                         mean_fraction=z.mean(),fewer=int((z.sum(1)<k).sum())))
            for depth in TAPS:
                j=int(side==672)
                a=x[:,j,j,1+int(depth==23),1]
                for radius,region in [(-1,None),*masks.items()]:
                    for scope in (["all"] if radius<0 else ["inside","outside"]):
                        if scope=="all":
                            mat=np.broadcast_to(reduce(a,k),(len(tiny),len(a)))
                        else:
                            allow=region if scope=="inside" else ~region
                            mat=np.stack([reduce(a[:,where],min(k,int(where.sum()))) for where in allow])
                            assert np.isfinite(mat).all()
                        for origin,q in evaluate(mat,tiny,neg,visible,hidden).items():
                            scores.append(dict(product=p,model=m,side=side,depth=depth,radius=radius,scope=scope,
                                               mask=origin,n=len(tiny),pair_n=len(hidden),**q))
                            if scope=="all" and origin=="donor":
                                for key,value in q.items():
                                    assert abs(value-scores[-2][key])<1.e-12
                                nreg+=1
    results=[];contrast=[];metrics=[]
    keycols=("model","side","depth","radius","scope")
    for group in dict.fromkeys(tuple(q[k] for k in keycols) for q in scores):
        entries=[q for q in scores if tuple(q[k] for k in keycols)==group]
        d=dict(zip(keycols,group))
        comparison={}
        for origin in ("own","donor"):
            subset=[r for r in entries if r["mask"]==origin]
            assert [r["product"] for r in subset]==list(P)
            size=sum(r["pair_n"] for r in subset)
            row=dict(**d,mask=origin,n=sum(r["n"] for r in subset),pair_n=size)
            assert (row["n"],size)==(213,145)
            comparison[origin]={}
            for key in ("au","m14","v_au","h_au","v_m14","h_m14","vh_au","vh_m14","win","margin"):
                v=np.array([r[key] for r in subset])
                row[key]=v.mean()
                comparison[origin][key]=v
            row["paired_win"]=sum(r["win"]*r["pair_n"] for r in subset)/size
            results.append(row)
            if origin=="own" and d["depth"]==20:
                print(*(d[k] for k in keycols),*(round(row[k],3) for k in ("m14","v_m14","h_m14","paired_win")))
                arm=f'{d["model"]}.{d["side"]}.{d["scope"]}.{d["radius"]}'
                metrics.append(metric("S07","six-dev-oracle",arm,"m14_own",row["m14"],"fraction","macro.csv"))
        delta=d.copy()
        for key in comparison["own"]:
            a=comparison["own"][key]-comparison["donor"][key]
            delta["diff_"+key]=a.mean()
            if key in ("m14","win"):
                loo=(a.sum()-a)/5
                delta["min_"+key]=loo.min()
                delta["max_"+key]=loo.max()
        contrast.append(delta)
    table("macro.csv",results)
    table("product.csv",scores)
    table("size.csv",stats)
    table("contrast.csv",contrast)
    dump_metrics(metrics)
    save("summary.json",dict(source=s01,s04=s04,products=P,tiny=213,matched=145,radii=RADII,checks=nreg,
        interpretation="Post-hoc mask oracle on already encoded heatmaps. Global attention may broadcast local information.",
        aggregation="Macro over products. paired_win pools 145 pairs, half ties. m14 always applies one support to all controls.",
        inside="Average of up to k largest eligible cells, using all of them if fewer than k.",
        donor="Each positive compared against each other tiny mask in product. For each visible, same mask on its paired hidden."))


if __name__=="__main__":
    main()
