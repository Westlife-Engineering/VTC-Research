"""S06. Preserve the candidate overlap graph while removing physical adjacency."""
import csv
import itertools
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import mask_cells
from scale.audit import macro,record
from scale.regions import restrict
from scale.score import load
from scale.shapes import placements,one
from scorecard import dump_metrics,metric,parents,read,table

REPEATS=64
VIEWS={"small":(392,2),"large":(672,6)}
FIELDS="m14 tiny_roc05 m14_hit tiny_pixel tiny_hit null micro fp win near_win auc_all".split()


def seed_permutations(n):
    rng=np.random.default_rng(1473+n)
    return np.stack([np.arange(n*n),*(rng.permutation(n*n) for _ in range(REPEATS))])


def main():
    source,s04=parents()[:2]
    assert read(s04)["source"]==source
    index=read(source)["index"]
    check={r["arm"]:r for r in csv.DictReader(parent_file(s04,"macro.csv").open())}
    data=[];totals=[];groups={};metrics=[]
    for view,(side,k) in VIEWS.items():
        n=side//28
        pi=seed_permutations(n)
        loc=placements(n,k)
        packed={}
        for m,p in itertools.product(("3B","7B"),P):
            model,size,name,rows,h,g,x=load(index[p][m][str(side)])
            assert (model,size,name)==(m,side,p)
            i=int(side==672)
            a=x[:,i,i,1,1]
            counts=mask_cells([rows[j] for j in g["pos"]],n)
            packed[m,p]=(rows,h,g,a,counts)
        all_heat=np.concatenate([r[3] for r in packed.values()]).astype(np.float64)
        parts=np.cumsum([len(r[3]) for r in packed.values()])[:-1]
        archive=dict(pi=pi.astype(np.int16),ids=np.array([r["id"] for q in packed.values() for r in q[0]+q[1]]))
        for trial,order in enumerate(pi):
            expired()
            # Always evaluate exactly the same list of relative supports.
            # Every entry in a support indexes the corresponding original image.
            chosen=order[one(all_heat[:,order],loc)]
            archive["trial_"+str(trial)]=chosen.astype(np.int16)
            for ((m,p),(rows,h,g,a,counts)),ix in zip(packed.items(),np.split(chosen,parts),strict=True):
                name=f"{m}.b20.{view}.k{k}.connected"
                if trial==0:
                    with np.load(parent_file(s04,m+"."+p+".npz"),allow_pickle=False) as f:
                        assert f["ids"].tolist()==[r["id"] for r in rows+h]
                        assert np.array_equal(f[name],ix)
                d,_=record(p,side,rows,g,counts,restrict(a,ix),name,k,model=m,view=view,trial=trial)
                data.append(d)
            for m in ("3B","7B"):
                q=macro([r for r in data[-12:] if r["model"]==m],"arm model view side k trial".split())
                totals.append(q)
                if trial==0:
                    for f in FIELDS:
                        assert abs(q[f]-float(check[q["arm"]][f]))<1.e-10
                groups.setdefault((m,view),[]).append(q)
            if trial%8==0:
                print(view,trial,len(loc),len(all_heat))
        np.savez_compressed(OUT/(view+".npz"),**archive)
    out=[];shift=[];sensitivity=[]
    for m,scope in itertools.product(("3B","7B"),("small","large","large_minus_small")):
        for f in FIELDS:
            vals={key:np.asarray([q[f] for q in groups[m,key]]) for key in VIEWS}
            vals["large_minus_small"]=vals["large"]-vals["small"]
            v=vals[scope]
            ctrl=v[1:]
            lo,hi=np.quantile(ctrl,[.025,.975])
            out.append(dict(model=m,scope=scope,metric=f,spatial=v[0],random=ctrl.mean(),
                            diff=v[0]-ctrl.mean(),lo=lo,hi=hi,min=ctrl.min(),max=ctrl.max(),
                            below=int((ctrl<v[0]).sum()),tied=int((ctrl==v[0]).sum())))
            if f in ("m14","m14_hit"):
                print(m,scope,f,*(round(z,4) for z in (v[0],ctrl.mean(),lo,hi)))
                metrics.append(metric("S06","six-dev",m+"."+scope,"spatial_minus_random_"+f,v[0]-ctrl.mean(),"fraction","summary.csv"))
        for p in P:
            part=[r for r in data if r["product"]==p and r["model"]==m]
            vals={key:np.asarray([r["m14"] for r in part if r["view"]==key]) for key in VIEWS}
            vals["large_minus_small"]=vals["large"]-vals["small"]
            v=vals[scope]
            shift.append(dict(product=p,model=m,scope=scope,spatial=v[0],random=v[1:].mean(),diff=v[0]-v[1:].mean()))
        diff=np.array([r["diff"] for r in shift[-6:]])
        loo=(diff.sum()-diff)/5
        sensitivity.append(dict(model=m,scope=scope,delta_m14=diff.mean(),min_loo=loo.min(),max_loo=loo.max(),
                                positive=int((diff>1.e-12).sum()),negative=int((diff< -1.e-12).sum())))
    table("summary.csv",out)
    table("sensitivity.csv",sensitivity)
    table("products.csv",shift)
    table("trial.csv",totals)
    table("trial-product.csv",data)
    dump_metrics(metrics)
    save("summary.json",dict(source=source,check=s04,repeats=REPEATS,views=VIEWS,
        evidence="All indices in original grid. Archive order 3B,7B then product, then parent order.",
        products=P,n=506,seed="1473+grid, independent by grid, shared across samples/products/towers",
        limitation="Permutation spread describes random grids on these images only. Spatial autocorrelation changes."))


if __name__=="__main__":
    main()
