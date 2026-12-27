"""N04. Does the small true-positive improvement at 5% dev FPR localize?"""
import numpy as np
from common import EXPAND, PRODUCTS, expired, save
from evidence.verify import load_map, mask_cells
from scorecard import parents, read, table
from support.ranks import diagnostic


def main():
    source,=parents()
    prev=read(source)
    index=read(prev["source"])["index"]
    product=[]
    methods=["raw","template","rotated","raw_median","template_median"]
    rates=[.025,.05,.1]
    fields=["micro","hit_alert","miss_alert","v_alert","h_alert","both_margin","close_margin"]
    for p in PRODUCTS+EXPAND:
        expired()
        prod,side,rows,h,g,names,x=load_map(index[p]["672"])
        assert (prod,side)==(p,672)
        z=x[:,names.index("20.raw.eight")].astype(float)
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        tiny=g["tiny"][g["pos"]]
        ids=g["pos"][tiny]
        assert len(h)==len(g["ix"])
        for fold,role in enumerate(prev["folds"]):
            template=z[role["memory"]].mean(0)
            for method in methods:
                m=z
                if method.startswith("template"):
                    m=z-template
                if method=="rotated":
                    m=z-template[::-1]
                if method.endswith("_median"):
                    m=m-np.median(m,axis=1,keepdims=True)
                ix=np.argsort(-m,axis=1,kind="stable")[:,:6]
                s=np.take_along_axis(m,ix,axis=1).mean(1)
                hit=np.take_along_axis(counts[tiny],ix[ids],axis=1).sum(1)>0
                for rate in rates:
                    w=diagnostic(s,g["neg"],rate)
                    a=w[g["ix"]]
                    b=w[len(rows):]
                    d=dict(product=p,arm=method,rate=rate,fold=fold,micro=float(w[ids].mean()),
                           hit_alert=float((w[ids]*hit).mean()),miss_alert=float((w[ids]*(~hit)).mean()),
                           v_alert=float(a.mean()),h_alert=float(b.mean()),both_margin=float((a-b).mean()),
                           close_margin=float((a-b)[g["close"]].mean()))
                    product.append(d)
    table("product.csv",product)
    summary=[]
    byprod=[]
    for rate in rates:
        for key in methods:
            part=[r for r in product if r["arm"]==key and r["rate"]==rate]
            assert len(part)==6*32
            for p in [*PRODUCTS,*EXPAND,"macro"]:
                rec=dict(rate=rate,arm=key,group=p)
                sub=part if p=="macro" else [r for r in part if r["product"]==p]
                for metric in fields:
                    vals=[float(np.mean([r[metric] for r in sub if r["fold"]==f])) for f in range(32)]
                    rec[metric]=float(np.median(vals))
                    rec[metric+"_lo"]=min(vals)
                    rec[metric+"_hi"]=max(vals)
                (summary if p=="macro" else byprod).append(rec)
                if p=="macro":
                    print(rate,key,*[round(rec[k],4) for k in fields])
    table("macro.csv",summary)
    table("by-product.csv",byprod)
    save("summary.json",dict(arms=summary,source=source,
        diagnostic="macro then median over 32 shared folds; rates depend on dev labels and cannot be used at inference"))


if __name__=="__main__":
    main()
