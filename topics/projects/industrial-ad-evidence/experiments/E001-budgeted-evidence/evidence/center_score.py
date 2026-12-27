"""H03. Reconstitute the 2 x 2 bank and normal-fit experiment and depth transitions."""
import numpy as np
from common import PRODUCTS, EXPAND, expired, parent_file, read_jsonl, paired, product_rows, save
from evidence.verify import groups, audit_maps, mask_cells, totals
from scorecard import dump_metrics, metric, table, parents, read
from vision.analyze import reduce


def main():
    source,*runs=parents()
    index=read(source)["index"]
    quality=[];norms=[];cross=[];check=[]
    for run in runs:
        expired()
        design=read(run,"design.json")
        p=design["p"]
        rows,h,g,refs=groups(p)
        n=len(rows)+len(h)
        first=product_rows(p,"manifest" if p in PRODUCTS else "extension")
        oldfit=first["fit"]
        assert design["normal_banks"]==[[r["id"] for r in b] for b in [refs,first["ref"]]]
        seq=rows+h+oldfit
        paired(read_jsonl(parent_file(run,"predictions.jsonl")),seq)
        assert design["ids"]==[r["id"] for r in seq]
        with np.load(parent_file(run,"arrays.npz"),allow_pickle=False) as f:
            x,old,stat,ix=[f[k] for k in ("x","old","statistics","ix")]
        assert np.isfinite(x).all() and np.isfinite(old).all() and np.isfinite(stat).all()
        dev=seq[16:len(rows)]
        pos=g["pos"]
        count=mask_cells([rows[i] for i in pos],14)
        for j,depth in enumerate(design["depths"]):
            for k,key in enumerate(design["arms"]):
                m=x[:n,j,k]
                d=audit_maps(m,rows,g,392,counts=count)
                quality.append(dict(product=p,side=392,arm=f"{depth}.{key}",**d))
            for role,idx in [("dev",np.arange(16,len(rows))),("normal",g["neg"]),("defect",g["pos"])]:
                v=stat[idx,j]
                peaks=x[idx,j,1].argmax(1)
                top=ix[idx,j,0]//4
                share=float(np.mean(peaks==top))
                v8=ix[idx,j]//4
                rec=dict(product=p,role=role,depth=depth,n=len(idx),dc_norm_same=share,
                         dc_top8_match=float((peaks[:,None]==v8).any(-1).mean()),
                         max_over_median=float(np.median(v[:,1]/v[:,0])),
                         mean_over_median=float(np.median(v[:,3]/v[:,0])))
                rec.update({k:float(np.median(v[:,u])) for u,k in enumerate(design["statistics"])})
                norms.append(rec)
        z=read(source,f"pairs-{p}-392.json")
        assert z["ids"]==[r["id"] for r in oldfit+dev] and z["controls"]==[r["id"] for r in h]
        orig=np.concatenate([z["x"],z["h"]])
        for j,depth in enumerate(design["full"]):
            b=x[:,design["depths"].index(depth),0]
            a=old[:,j]
            compare=orig[:,z["columns"].index(f"b{depth}p.near")]
            now=reduce(np.r_[a[n:],a[16:n]],2)
            err=float(np.max(abs(now-compare)))
            assert err<1e-5
            flips=int(np.count_nonzero((compare[16:len(rows)]>max(compare[:16]))!=(now[16:len(rows)]>max(now[:16]))))
            check.append(dict(product=p,depth=depth,max_abs=err,flips=flips))
            for bank,maps in [("prior",a),("extra",b)]:
                for fit,v in [("fit",maps[n:]),("trainfit",maps[:16])]:
                    shape=np.concatenate([v,maps[16:n]])
                    d=audit_maps(shape,rows,g,392,counts=count)
                    cross.append(dict(product=p,side=392,arm=f"{depth}.{bank}.{fit}",**d))
    total=totals(quality)
    combo=totals(cross)
    table("quality.csv",quality)
    table("macro.csv",total)
    table("cross.csv",cross)
    table("combination.csv",combo)
    table("norm.csv",norms)
    table("regression.csv",check)
    items=[]
    for r in combo:
        if r["arm"].startswith("20."):
            for k in ["micro","fp"]:
                items.append(metric("H03","six-dev",r["arm"],k,r[k],"objects","combination.csv"))
    dump_metrics(items)
    save("summary.json",dict(products=6,queries=506,visibility=172,fit_per_source=16,checks=len(check),
                              old_path_max_diff=max(z["max_abs"] for z in check),
                              old_path_threshold_flips=sum(z["flips"] for z in check)))


if __name__=="__main__":
    main()
