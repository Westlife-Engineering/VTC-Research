"""C13b. Measure true pixel coverage after a single rectangle per arm was archived."""
import csv
from collections import defaultdict
import numpy as np
from common import PRODUCTS,EXPAND,parent_file,read_jsonl,product_rows,expired,save
from evidence.verify import mask_pixels
from scorecard import read,table,metric,parents,dump_metrics
from semanticpair.geometry import MAIN
from semanticpair.box import SIZE,SHAPES

P=PRODUCTS+EXPAND


def touch(xy,r):
    # Sum the mask over all half-open rectangles without interpolation.
    mat=np.zeros((SIZE+1,SIZE+1),np.int32)
    mat[xy[0]+1,xy[1]+1]=1
    mat.cumsum(0,out=mat)
    mat.cumsum(1,out=mat)
    y,x,u,v=np.moveaxis(r,-1,0)
    return mat[u,v]-mat[u,x]-mat[y,v]+mat[y,x]


def context(run):
    with parent_file(run,"paired-items.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["loc"]=="hot" and r["shade"]=="rgb" and r["kind"]=="visibility"]
    assert len(rows)==172
    return {r["u"]:dict(c11win=int(float(r["defective.single"])>0),c11gap=float(r["defective.single"]),
                        c11hit=int(r["hot_hit"])) for r in rows}


def collect(run,prior):
    settings=read(run)
    obs=read_jsonl(parent_file(run,"predictions.jsonl"))
    assert len(obs)==506 and settings["primary"]==MAIN+".dynamic"
    assert read(settings["source"])["audit"]==prior
    data={v["uid"]:v for v in obs}
    arms=list(obs[0]["coords"])
    assert len(arms)==settings["arms"]==72
    c11=context(prior)
    cov=[]
    null_cov=[]
    null_hit=[]
    null_half=[]
    shapes=[]
    meta=[]
    negatives=[]
    for p in P:
        expired()
        pool=product_rows(p,"manifest" if p in PRODUCTS else "extension",("dev",))["dev"]
        pos=[]
        for r in pool:
            item=data.pop(r["id"])
            assert item["product"]==p and item["uid"]!=item["donor"] and list(item["coords"])==arms
            rect=np.array(list(item["coords"].values()))
            hw=rect[:,2:]-rect[:,:2]
            assert np.all(hw.prod(1)==21316) and rect.min()>=0 and rect.max()<=SIZE
            choices=item["choice"]
            prop=dict(product=p,id=r["id"],disagree=int(choices["lang"]!=choices["b20"]),
                      rerank=choices["b20"],interior=int(not item["options"][MAIN]["border"]),
                      **{f"select_{k}":v for k,v in choices.items()})
            k=[SHAPES.index(tuple(z)) for z in hw]
            if not r["label"]:
                negatives.append((prop,k))
                continue
            prop.update(tiny=int(r["tiny"]),pixels=r["mask_pixels"],visible=int(r["id"] in c11))
            if prop["visible"]:
                prop.update(c11.pop(r["id"]))
            meta.append(prop)
            pos.append((r,rect))
            shapes.append(k)
        rect=np.stack([v for r,v in pos])
        matched=[]
        for r,_ in pos:
            xy=mask_pixels(r["mask_path"],r["mask_sha256"])
            assert len(xy[0])==r["mask_pixels"]
            matched.append(touch(xy,rect)/float(len(xy[0])))
        # indexed by mask, selected image, arm
        q=np.stack(matched)
        i=np.arange(len(pos))
        cov.append(q[i,i])
        for target,fn in ((null_cov,lambda z:z),(null_hit,lambda z:z>0),(null_half,lambda z:z>.5)):
            x=fn(q)
            target.append((x.sum(0)-x[i,i])/(len(i)-1))
    assert not data and not c11 and len(negatives)==231 and len(meta)==275
    return meta,arms,np.vstack(cov),np.vstack(null_cov),np.vstack(null_hit),np.vstack(null_half),np.asarray(shapes),negatives


def scopes(r):
    b=["all","tiny" if r["tiny"] else "large","interior" if r["interior"] else "edge",
       "disagree" if r["disagree"] else "agree","rerank" if r["rerank"] else "retain"]
    if r["visible"]:
        b.extend(["visible","v_hit" if r["c11hit"] else "v_miss","v_win" if r["c11win"] else "v_notwin"])
    return b


def main():
    run,prior=parents()[:2]
    meta,arms,cov,nc,nh,nt,shapes,neg=collect(run,prior)
    assert np.isfinite(cov).all() and cov.min()>=0 and cov.max()<=1
    groups=defaultdict(list)
    for i,r in enumerate(meta):
        for scope in scopes(r):
            groups[scope,"all"].append(i)
            if scope in ("all","tiny"):
                groups[scope,r["product"]].append(i)
    report=[]
    effects=[]
    for (scope,p),ix in groups.items():
        n=len(ix)
        header=dict(scope=scope,product=p,n=n)
        z=cov[ix]
        h=shapes[ix]
        for j,arm in enumerate(arms):
            x=z[:,j]
            report.append(dict(**header,arm=arm,cover=x.mean(),median=np.median(x),half=int((x>.5).sum()),
                hit=int((x>0).sum()),full=int((x==1).sum()),sliver=int(((x>0)&(x<=.5)).sum()),
                square=int((h[:,j]==0).sum()),wide=int((h[:,j]==1).sum()),tall=int((h[:,j]==2).sum()),
                other_cover=nc[ix,j].mean(),other_hit=nh[ix,j].sum(),other_half=nt[ix,j].sum()))
        if p=="all":
            names=np.array([meta[i]["product"] for i in ix])
            rng=np.random.default_rng(3131)
            boot=np.hstack([rng.choice(np.flatnonzero(names==q),(4096,int((names==q).sum())))
                             for q in P if (names==q).any()])
        pairs=[(MAIN+".dynamic",MAIN+"."+b) for b in ("square","transpose","permuted","random","wide","tall")]
        pairs.extend([(MAIN+".square","b20.box.square"),(MAIN+".dynamic","b20.box.dynamic"),
                       ("free20.dynamic","free20.square"),("free16.dynamic","free16.square"),
                       ("free20.square",MAIN+".square"),("free20.dynamic",MAIN+".dynamic"),
                       ("b16.peak.square","first.peak.square"),("lang.peak.square",MAIN+".square"),
                       ("lang.peak.dynamic",MAIN+".dynamic"),("b20.box.square","lang.box.square")])
        for arm,base in pairs:
            u=z[:,arms.index(arm)]
            v=z[:,arms.index(base)]
            d=u-v
            q=(u>.5).astype(int)-(v>.5)
            b=(u>0).astype(int)-(v>0)
            rec=dict(**header,arm=arm,base=base,delta=d.mean(),up=int((d>0).sum()),down=int((d<0).sum()),
                     half_gain=int((q>0).sum()),half_loss=int((q<0).sum()),hit_gain=int((b>0).sum()),hit_loss=int((b<0).sum()))
            if p=="all":
                rec["lo"],rec["hi"]=np.quantile(d[boot].mean(1),[.025,.975])
                rec["half_lo"],rec["half_hi"]=np.quantile(q[boot].sum(1),[.025,.975])
            effects.append(rec)
    table("panel.csv",report)
    table("effects.csv",effects)
    table("coverage.csv",[dict(**r,**dict(zip(arms,cov[i]))) for i,r in enumerate(meta)])
    table("negative.csv",[dict(**r,**dict(zip(arms,k))) for r,k in neg])
    primary=[r for r in report if r["scope"]=="all" and r["product"]=="all"]
    dump_metrics([metric("C13","dev",r["arm"],"coverage",r["cover"],"fraction","panel.csv") for r in primary])
    save("summary.json",dict(run=run,prior=prior,n=len(meta),arms=arms,
        design="All on native 1024 grid. Strictly more than half. Same product every alternative positive mask.",
        main=next(r for r in primary if r["arm"]==MAIN+".dynamic")))
if __name__=="__main__":
    main()
