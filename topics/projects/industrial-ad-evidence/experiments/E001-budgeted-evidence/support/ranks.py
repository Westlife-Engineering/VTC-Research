"""J05. Inspect ranking bands without looking at annotations during selection."""
import numpy as np
from common import OUT, PRODUCTS, EXPAND, expired, save
from bias.pair_score import summary
from evidence.verify import mask_cells
from scorecard import read, table, parents
from support.score import load, changes, compare, bootstrap


def diagnostic(z,neg,rate):
    normal=z[neg]
    c=np.sort(normal)[int(np.ceil(len(normal)*(1-rate)))-1]
    t=(len(normal)*rate-(normal>c).sum())/(normal==c).sum()
    w=(z>c).astype(float)+(z==c)*t
    assert abs(w[neg].mean()-rate)<1e-8
    return w


def assess(x,p,key,rows,g,counts):
    order=np.argsort(-x,axis=1,kind="stable")
    values=np.take_along_axis(x,order,axis=1).astype(float)
    pos,neg,match=g["pos"],g["neg"],g["ix"]
    tiny=g["tiny"][pos]
    ids=pos[tiny]
    n=len(rows)
    r=[]
    paired={}
    for band,start,end in (("top",0,2),("third",2,6),("later",6,10),("wide",0,6),("median",287,289)):
        z=values[:,start:end].mean(1)
        d=summary(z[:n],z[n:],**g)
        tp=z>d["cut"]
        if start==0 and end==2:
            base=tp
        hit_matrix=counts[:,order[pos,start:end]].sum(-1)>0
        hit=hit_matrix.diagonal()
        if band=="top":
            first=hit
        other=((hit_matrix.sum(1)-hit)/(len(pos)-1))[tiny].sum()
        new=tp[ids]&~base[ids]
        lose=base[ids]&~tp[ids]
        # Remove one training normal per product, no label-dependent choice.
        thresholds=np.array([np.delete(z[:16],i).max() for i in range(16)])
        b=z[:,None]>thresholds[None,:]
        delta=z[match]-z[n:]
        wins=(delta>0).astype(float)+.5*(delta==0)
        paired[band]=dict(win=wins,near=wins[g["close"]],micro=tp[ids],fp=tp[neg],hit=hit[tiny])
        d.update(product=p,arm=key,band=band,hit=int(hit[tiny].sum()),null=float(other),
                hit_new=int((hit[tiny]&~first[tiny]).sum()),up=int(new.sum()),down=int(lose.sum()),
                up_hit=int((new&hit[tiny]).sum()),up_new=int((new&hit[tiny]&~first[tiny]).sum()),
                max_micro=int(b[ids].sum(0).max()),max_fp=int(b[neg].sum(0).max()))
        for rate in (.025,.05,.1):
            w=diagnostic(z,neg,rate)
            d["roc"+str(int(rate*1000))]=float(w[ids].mean())
        r.append(d)
    return r,paired


def main():
    source,=parents()
    index=read(source)["index"][str(672)]
    stats=[]
    effects={}
    for p in PRODUCTS+EXPAND:
        expired()
        prod,side,rows,h,g,names,x,_=load(index[p])
        assert p==prod and side==672
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        effects[p]={}
        for key in ("independent","query_mean"):
            detailed,paired=assess(x[:,names.index(key)],p,key,rows,g,counts)
            stats.extend(detailed)
            effects[p].update({key+"."+name:compare(t,paired["top"]) for name,t in paired.items()})
    table("product.csv",stats)
    keys=list(effects[PRODUCTS[0]])
    limits=bootstrap(effects,keys)
    total=[]
    for name in keys:
        part=[v for v in stats if v["arm"]+"."+v["band"]==name]
        assert len(part)==6
        fields=("hit null hit_new win near_win tp micro fp max_micro max_fp up down up_hit up_new").split()
        d={k:sum(x[k] for x in part) for k in fields}
        for k in "auc_all v_norm h_norm v_h roc25 roc50 roc100".split():
            d[k]=float(np.mean([x[k] for x in part]))
        vec={k:np.concatenate([effects[p][name][k] for p in PRODUCTS+EXPAND]) for k in effects[PRODUCTS[0]][name]}
        total.append(dict(arm=name,**d,**changes(vec),**limits[name]))
        print(name,*[round(v,4) for v in d.values()])
    table("all.csv",total)
    save("summary.json",dict(outputs=total,source=source,development=True,threshold="max trainfit per product",
        max_sensitivity="sum of largest count for each product when dropping 1 training normal from each",
        bands="ranks 1-2,3-6,7-10,1-6,288-289 among 576 cells, stable descending"))


if __name__=="__main__":
    main()
