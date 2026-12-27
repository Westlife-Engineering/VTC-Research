"""J04. Pixel-area-aware controls for the raw versus query-mean reversal."""
import numpy as np
from bias.pair_score import summary
from common import EXPAND, PRODUCTS, expired, save
from evidence.verify import localization, mask_cells
from scorecard import parents, read, roc_weights, table
from support.score import bootstrap, compare, changes, load
from vision.analyze import reduce


def alternatives(x,grid,k):
    n=grid*grid
    cells=np.arange(n)
    coords=np.stack((cells//grid,cells%grid),axis=1)
    radius=np.abs(coords[:,None]-coords).max(-1)<=1
    nearby=x@radius.astype(float)
    nearby/=radius.sum(0)
    # Keep values at greedy, non-adjacent peaks and suppress every unchosen cell.
    left=x.copy()
    selected=np.full_like(x,-np.inf)
    rows=np.arange(len(x))
    for _ in range(k):
        peak=left.argmax(-1)
        selected[rows,peak]=x[rows,peak]
        left[radius[peak]]=-np.inf
    assert (np.isfinite(selected).sum(1)==k).all()
    return dict(raw=x,nms=selected,smooth=nearby)


def score(p,side,rows,g,counts,x,key,k):
    z=reduce(x,k)
    m=len(rows)
    r=summary(z[:m],z[m:],**g)
    pos,neg=g["pos"],g["neg"]
    tiny=g["tiny"][pos]
    loc=localization(x[pos],counts,k)
    alert=z>r["cut"]
    hit=loc["hit"][tiny]
    matched=z[g["ix"]]-z[m:]
    win=(matched>0).astype(float)+.5*(matched==0)
    sample=dict(hit=hit,win=win,near=win[g["close"]],micro=alert[pos[tiny]],
                fp=alert[neg],both=alert[pos[tiny]]&hit)
    ix=np.argsort(-x[pos[tiny]],axis=1,kind="stable")[:,:2]
    grid=side//28
    adjacent=(abs(ix[:,0]//grid-ix[:,1]//grid)<=1)&(abs(ix[:,0]%grid-ix[:,1]%grid)<=1)
    r.update(product=p,side=side,arm=key,k=k,area=k/(grid*grid),
             tiny_hit=int(hit.sum()),tiny_hit_alert=int(sample["both"].sum()),
             tiny_pixel=float(loc["coverage"][tiny].mean()),null=float(loc["other"][tiny].sum()),
             tiny_roc05=float(roc_weights(z,neg)[pos[tiny]].mean()),adjacent=int(adjacent.sum()))
    return r,sample


def main():
    index={read(run)["side"]:read(run)["index"] for run in parents()}
    assert set(index)=={392,672}
    outputs=[]
    samples={}
    for p in PRODUCTS+EXPAND:
        samples[p]={}
        order=None
        for side in (392,672):
            expired()
            product,size,rows,h,g,names,x,_=load(index[side][p])
            assert (product,size)==(p,side)
            ids=[r["id"] for r in rows+h]
            if order is not None:
                assert order==ids
            order=ids
            grid=side//28
            counts=mask_cells([rows[i] for i in g["pos"]],grid)
            for key in ("independent","query_mean","post_mean","bijection"):
                heat=x[:,names.index(key)]
                for k in sorted({2,round(grid*grid*.01)}):
                    for kind,mat in alternatives(heat,grid,k).items():
                        name=f"{side}.{key}.{kind}.{k}"
                        d,v=score(p,side,rows,g,counts,mat,name,k)
                        samples[p][name]=v
                        outputs.append(d)
    table("product.csv",outputs)
    rows=[]
    for key in samples[PRODUCTS[0]]:
        a=[r for r in outputs if r["arm"]==key]
        assert len(a)==6
        d=dict(arm=key,area=a[0]["area"])
        for field in "win tie near_win near_tie tiny_hit tiny_hit_alert micro fp null adjacent".split():
            d[field]=sum(r[field] for r in a)
        for field in "auc_all tiny_pixel tiny_roc05".split():
            d[field]=float(np.mean([r[field] for r in a]))
        rows.append(d)
        print(key,d["win"],d["near_win"],d["tiny_hit"],d["micro"],d["fp"],d["adjacent"],round(d["tiny_roc05"],3))
    table("all.csv",rows)
    diffs={}
    for p,r in samples.items():
        q={}
        for side,k in ((392,2),(672,2),(672,6)):
            ref=f"{side}.independent.raw.{k}"
            for measure in ["query_mean.raw","post_mean.raw","independent.nms","independent.smooth"]:
                q[f"{side}.{measure}.{k}"]=compare(r[f"{side}.{measure}.{k}"],r[ref])
        for k in (2,6):
            q[f"interaction.query.{k}"]=compare(q[f"672.query_mean.raw.{k}"],q["392.query_mean.raw.2"])
            q[f"interaction.post.{k}"]=compare(q[f"672.post_mean.raw.{k}"],q["392.post_mean.raw.2"])
        diffs[p]=q
    names=list(diffs[PRODUCTS[0]])
    limits=bootstrap(diffs,names)
    output=[]
    for name in names:
        values={field:np.concatenate([diffs[p][name][field] for p in PRODUCTS+EXPAND])
                for field in diffs[PRODUCTS[0]][name]}
        output.append(dict(arm=name,**changes(values),**limits[name]))
    table("contrast.csv",output)
    save("summary.json",dict(index=index,rows=rows,contrasts=output,area="k divided by cell count",
                          interpretation="Within-product paired bootstrap conditions on selected products and fit cuts."))


if __name__=="__main__":
    main()
