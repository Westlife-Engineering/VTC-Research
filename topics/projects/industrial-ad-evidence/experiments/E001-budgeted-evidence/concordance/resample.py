"""N03. Repeated disjoint normal-template/fit splits with the same dev objects."""
import numpy as np
from bias.pair_score import summary
from common import EXPAND, PRODUCTS, expired, save
from concordance.rank import transform
from evidence.verify import load_map, mask_cells
from scorecard import parents, read, roc_weights, table


def folds():
    rng=np.random.default_rng(43)
    for i in range(16):
        ix=np.arange(16) if i==0 else rng.permutation(16)
        yield ix[:8],ix[8:]
        yield ix[8:],ix[:8]


def main():
    source,=parents()
    index=read(source)["index"]
    rows_out=[]
    fold_out=[]
    result=[]
    for side in (392,672):
        for p in PRODUCTS+EXPAND:
            prod,size,rows,h,g,names,x=load_map(index[p][str(side)])
            assert prod==p and size==side
            k=round((side//28)**2*.01)
            a,b=[x[:,names.index(f"{i}.raw.eight")].astype(float) for i in (16,20)]
            _,f=transform(a)
            _,j=transform(b)
            bases=dict(b20=b,minimum=np.minimum(a,b),center=np.minimum(f,j))
            n=len(rows)
            counts=mask_cells([rows[i] for i in g["pos"]],side//28)
            tiny=g["tiny"][g["pos"]]
            ids=g["pos"][tiny]
            original=read(source,f"{p}-{side}.json")
            assert original["ids"]==[r["id"] for r in rows[8:]+h]
            for t,(memory,fit) in enumerate(folds()):
                expired()
                assert sorted(np.r_[memory,fit].tolist())==list(range(16))
                for key,base in bases.items():
                    prior=base[memory].mean(0)
                    for method,d in [("raw",0.),("template",prior),("rotated",prior[::-1])]:
                        mat=base-d
                        picks=np.argsort(-mat,axis=1,kind="stable")[:,:k]
                        z=np.take_along_axis(mat,picks,1).mean(1)
                        if t==0 and method!="rotated":
                            alias=dict(b20="mag_b20",minimum="mag_joint",center="center_joint")[key]
                            old=original["values"][key if method=="raw" else alias]
                            assert np.max(abs(z[8:]-old["scores"]))<1e-12
                            assert np.array_equal(picks[8:],old["ix"])
                        hit=np.take_along_axis(counts[tiny],picks[ids],axis=1).sum(1)>0
                        flags=z>z[fit].max()
                        w=roc_weights(z,g["neg"])[ids]
                        m=summary(z[:n],z[n:],**g)
                        rows_out.append(dict(side=side,product=p,arm=key+"."+method,fold=t,
                            fp=int(flags[g["neg"]].sum()),micro=int(flags[ids].sum()),joint=int((flags[ids]&hit).sum()),
                            win=m["win"],near=m["near_win"],hit=int(hit.sum()),auc=m["auc_all"],h_norm=m["h_norm"],
                            recall05=float(w.mean()),joint05=float((w*hit).mean())))
        keys=sorted({r["arm"] for r in rows_out})
        for key in keys:
            for t in range(32):
                part=[r for r in rows_out if (r["arm"],r["fold"],r["side"])==(key,t,side)]
                assert len(part)==6
                stats={k:sum(r[k] for r in part) for k in ("fp","micro","joint","win","near","hit")}
                for k in ("auc","h_norm","recall05","joint05"):
                    stats[k]=float(np.mean([r[k] for r in part]))
                fold_out.append(dict(arm=key,side=side,fold=t,**stats))
            block=[d for d in fold_out if d["side"]==side and d["arm"]==key]
            limits={}
            for k in stats:
                v=[d[k] for d in block]
                limits.update({k+"_lo":min(v),k+"_median":float(np.median(v)),k+"_hi":max(v)})
            result.append(dict(side=side,arm=key,**limits))
            print(side,key,*[round(limits[k+"_median"],4) for k in stats])
    table("all.csv",result)
    table("fold.csv",fold_out)
    table("product.csv",rows_out)
    save("summary.json",dict(source=source,folds=[dict(memory=x.tolist(),fit=y.tolist()) for x,y in folds()],
        rows=result,scope="32 repeated splits of the same 16 normal objects per product; dev held fixed"))


if __name__=="__main__":
    main()
