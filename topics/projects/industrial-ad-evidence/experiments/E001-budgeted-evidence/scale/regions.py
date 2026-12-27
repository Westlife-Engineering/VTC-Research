"""S04. Equal k at each scale, matched constraints, and post hoc component counts."""
import csv
from itertools import product
import numpy as np
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import mask_cells
from scale.audit import record,effect,macro,pooled
from scale.score import D,load,tag
from scale.shapes import placements,supports,components
from scorecard import dump_metrics,metric,parents,read,table
from vision.analyze import reduce

VIEWS=("small","interp","large")


def geometry(ix,counts,g,grid):
    roots,span=components(ix,grid)
    ids=np.arange(ix.shape[1])
    nr=(roots==ids).sum(1)
    pos,neg=g["pos"],g["neg"]
    mask=g["tiny"][pos]
    tiny=pos[mask]
    actual=np.take_along_axis(counts,ix[pos],1)[mask]>0
    matched=((roots[tiny,:,None]==ids)&actual[:,:,None]).any(axis=1).sum(1)
    assert (matched<=nr[tiny]).all()
    sub=nr[tiny]>1
    return dict(tiny_regions=nr[tiny].mean(),negative_regions=nr[neg].mean(),
                tiny_span=span[tiny].mean(),negative_span=span[neg].mean(),
                neg_scattered=int((nr[neg]>1).sum()),tiny_scattered=int(sub.sum()),
                scattered_none=int((sub&(matched==0)).sum()),scattered_one=int((sub&(matched==1)).sum()),
                scattered_many=int((matched>=2).sum()),tiny_gt_cells=int(actual.sum()),
                gt_many_cells=int((actual.sum(1)>1).sum()))


def comparisons():
    for view in VIEWS:
        for k in (2,6):
            for name in (["connected"] if k==2 else ["connected","pair","rectangle"]):
                yield f"{view}.k{k}.free_{name}",f"{view}.k{k}.free",f"{view}.k{k}.{name}"
        for a,b in (("rectangle","connected"),("connected","pair")):
            yield f"{view}.k6.{a}_{b}",f"{view}.k6.{a}",f"{view}.k6.{b}"
    for lo,hi in [("small","large"),("small","interp"),("interp","large")]:
        for a,b,k,j in [("free","free",2,6),("connected","connected",2,6),
                        ("connected","rectangle",2,6),("free","pair",2,6),
                        ("free","free",2,2),("connected","connected",2,2),
                        ("free","free",6,6),("pair","pair",6,6),
                        ("connected","connected",6,6),("rectangle","rectangle",6,6)]:
            yield f"{lo}_{hi}.k{k}{j}.{a}_{b}",f"{lo}.k{k}.{a}",f"{hi}.k{j}.{b}"


def restrict(x,ix):
    values=np.take_along_axis(x,ix,axis=1)
    y=np.full_like(x,-np.inf)
    np.put_along_axis(y,ix,values,axis=1)
    assert np.isfinite(y).sum()==ix.size and np.isfinite(reduce(y,ix.shape[1])).all()
    return y


def main():
    source=parents()[0]
    index=read(source)["index"]
    previous={r["arm"]:r for r in csv.DictReader(parent_file(source,"macro.csv").open())}
    data=[];paired=[];verified=0
    for p,m in product(P,("3B","7B")):
        cache={k:{} for k in D}
        kept={};order0=None
        for side in (392,672):
            model,s,name,rows,h,g,x=load(index[p][m][str(side)])
            assert (model,s,name)==(m,side,p)
            order=[r["id"] for r in rows+h]
            order0=order0 or order
            assert order0==order
            grid=side//28
            counts=mask_cells([rows[i] for i in g["pos"]],grid)
            for view,i in ([("small",0)] if side==392 else [("interp",0),("large",1)]):
                for j,depth in enumerate(D):
                    expired()
                    a=x[:,i,i,j,1]
                    for k in (2,6):
                        masks=supports(a,grid,k)
                        free=reduce(a,k)
                        for label,ix in masks.items():
                            local=f"{view}.k{k}.{label}"
                            full=f"{m}.b{depth}."+local
                            kept[full]=ix.astype(np.int16)
                            mat=restrict(a,ix)
                            z=reduce(mat,k)
                            assert (z<=free+1e-13).all()
                            if label=="free":
                                assert np.array_equal(z,free)
                            loss=free-z
                            tiny=g["pos"][g["tiny"][g["pos"]]]
                            r,obs=record(p,side,rows,g,counts,mat,full,k,model=m,depth=depth,
                                         view=view,shape=label,loss_negative=loss[g["neg"]].mean(),
                                         loss_tiny=loss[tiny].mean(),**geometry(ix,counts,g,grid))
                            assert r["scattered_none"]+r["scattered_one"]+r["scattered_many"]==r["tiny_scattered"]
                            if label in ("rectangle","connected"):
                                assert r["tiny_scattered"]==r["neg_scattered"]==0
                            if label=="free" and k==6:
                                assert np.array_equal(obs["hit"],np.take_along_axis(counts,ix[g["pos"]],1).sum(1)[g["tiny"][g["pos"]]]>0)
                            data.append(r)
                            cache[depth][local]=(r,obs)
        np.savez_compressed(OUT/(m+"."+p+".npz"),ids=np.asarray(order0),**kept)
        for depth,arms in cache.items():
            for ident,left,right in comparisons():
                paired.append(dict(product=p,model=m,depth=depth,contrast=ident,left=left,right=right,
                                   **effect(arms[left],arms[right])))
        print(p,m,len(data))
    totals=[]
    for arm in sorted({r["arm"] for r in data}):
        rows=[r for r in data if r["arm"]==arm]
        d=macro(rows,"arm model depth view side k shape".split())
        for k in "neg_scattered tiny_scattered scattered_none scattered_one scattered_many tiny_gt_cells gt_many_cells".split():
            d[k]=sum(r[k] for r in rows)
        for k in "tiny_regions negative_regions tiny_span negative_span loss_tiny loss_negative".split():
            d[k]=np.mean([r[k] for r in rows])
        if d["shape"]=="free" and (d["side"]==672 or d["k"]==2):
            q=672 if d["view"]=="large" else 392
            ctrl=previous[tag(d["model"],d["side"],q,q,d["depth"],1,d["k"])]
            for field in ("tiny_hit","micro","fp","win","m14","m14_hit","tiny_roc05","auc_all"):
                assert abs(d[field]-float(ctrl[field]))<1.e-10,(arm,field)
            verified+=1
        totals.append(d)
    assert verified==30
    contrasts=[];metrics=[]
    for m,depth in product(("3B","7B"),D):
        for key,a,b in comparisons():
            group=[r for r in paired if (r["model"],r["depth"],r["contrast"])==(m,depth,key)]
            d=pooled(group,"model depth contrast left right".split())
            contrasts.append(d)
            if depth==20 and key.startswith("small_large.k26"):
                print(m,key,*(round(d[k],3) for k in ("m14_diff","m14_diff_min","m14_diff_max","delta_m14_hit","delta_win")))
                metrics.append(metric("S04","six-dev",m+"."+key,"delta_m14",d["m14_diff"],"fraction","contrasts.csv"))
    table("macro.csv",totals)
    table("contrasts.csv",contrasts)
    table("product.csv",data)
    table("paired.csv",paired)
    dump_metrics(metrics)
    save("summary.json",dict(source=source,verified_arms=verified,rows=506,pairs=172,arms=len(totals),
        shapes={str(n):[len(placements(n,k)) for k in (2,3,6)] for n in (14,24)},
        controls="2 or 6 supports, uniform weights. Max disjoint pair may touch. Use physical grid, no wraparound.",
        components="4-connectivity. Post hoc count of selected components intersecting some defect pixel, not defect instances.",
        roles="Stored support IDs in parent sample order. No mask in decisions. Macro across 6 products except explicit counts."))


if __name__=="__main__":
    main()
