"""X04j. Compare routing at fixed nearest-neighbor support with the full bank."""
import csv
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P
from cacheorigin.subsets import read_input,SCORES,COUNTS
from evidence.verify import mask_cells
from scale.audit import record,effect
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

EXTRA="used same_patch avg_error alert_cut_shift tail_shift choices max_rows".split()
SWAPS="micro_up micro_down fp_up fp_down".split()


def compare(p,idx,job,root,checks,control,scores,case):
    rows,h,g,x,keep=read_input(root,p)
    counts=mask_cells([rows[q] for q in g["pos"]],14)
    with np.load(parent_file(job,p+".npz"),allow_pickle=False) as f:
        order=f["order"];raster=f["raster"]
    n=len(rows+h)
    assert order.shape==(n,3,96,8)
    assert all(sha(o.tobytes())==checks[r["id"]]["sha"] and sha(m.tobytes())==checks[r["id"]]["raster"]
               for o,m,r in zip(order,raster,rows+h,strict=True))
    assert np.all(order[:,2]==order[:,2,:1])
    assert np.all(order[:,1]==np.stack([np.argsort(r[:,sel].T,axis=1,kind="stable") for r,sel in zip(raster,keep)]))
    ids=np.where(keep)[1].reshape(n,96)
    valid=(3-np.isin(ids//14,[0,13]).astype(int))*(3-np.isin(ids%14,[0,13]).astype(int))
    neg=g["neg"]
    pos=g["pos"];tiny=pos[g["tiny"][pos]]
    raw=x[:,0,0].transpose(1,2,3,0)
    full=raw.min(-1)
    dev=np.arange(16,len(rows))
    jobs=[("full",8,0,order[:,0])]
    for k in (2,4):
        for j,key in enumerate(("near","center","image")):
            jobs.append((key,k,0,order[:,j,:,:k]))
        jobs.append(("shift",k,0,np.roll(order[:,0,:,:k],48,axis=1)))
        for j in range(16):
            rand=np.random.default_rng([147,idx,j]).random((n,96,8)).argsort(-1)
            jobs.append(("random",k,j,rand[:,:,:k]))
    for arm,k,seed,ix in jobs:
        expired()
        best=np.take_along_axis(raw,ix[:,:,None,:],-1).min(-1)
        assert (best>=full).all() and (k!=8 or np.array_equal(best,full))
        mat=np.full((n,196),-10000.,np.float32)
        mat[keep]=best.max(-1).ravel()
        z=reduce(mat,2)
        label=arm+str(k)
        obs=record(p,392,rows,g,counts,mat,label,2)
        d=obs[0]
        if arm=="full":
            base=obs
            baseline=z
            for name in ("micro","fp","m14","win","tiny_hit"):
                assert abs(d[name]-float(control[p][name]))<1.e-10
        delta=effect(base,obs)
        assert (z>=baseline).all()
        distinct=np.any(ix[dev,:,:,None]==np.arange(8),axis=(1,2)).sum(1)
        result=dict(product=p,arm=label,k=k,seed=seed,
                    normal=z[neg].mean(),normal_peak=z[neg].max(),tiny=z[tiny].mean(),
                    used=distinct.mean(),same_patch=(best[dev]==full[dev]).mean(),avg_error=(z-baseline)[dev].mean(),
                    alert_cut_shift=d["cut"]-base[0]["cut"],tail_shift=z[neg].max()-baseline[neg].max(),
                    choices=(valid[dev].sum(1)*16*k).mean(),max_rows=96*9*16*k)
        for name in SCORES+COUNTS:
            if name not in result:
                result[name]=d[name]
        for name in SWAPS:
            result[name]=delta[name]
        scores.append(result)
        if p=="bottle_cap" and arm!="random":
            for i in (2,4,16,46):
                selected=[int(1 in ix[i,ids[i]==j]) if j in ids[i] else -1 for j in (182,183)]
                case.append(dict(arm=label,row=i,score=z[i],baseline=baseline[i],slot2_182=selected[0],
                     slot2_183=selected[1],cut=d["cut"],fit_idx=z[:16].argmax(),high_idx=neg[z[neg].argmax()],
                     micro=d["micro"],fp=d["fp"]))


def main():
    job=parents()[0]
    info=read(job)
    control={r["product"]:r for r in csv.DictReader(parent_file(info["census"],"all.csv").open())
             if r["arm"]=="U" and r["support"]=="local" and r["bits"]=="255"}
    checks={r["id"]:r for r in csv.DictReader(parent_file(job,"checks.csv").open())}
    results=[];case=[]
    for i,p in enumerate(P):
        compare(p,i,job,info["index"][p],checks,control,results,case)
    macro=[];product=[];metrics=[]
    for arm in dict.fromkeys(r["arm"] for r in results):
        stats=[]
        for p in P:
            rows=[r for r in results if r["arm"]==arm and r["product"]==p]
            assert len(rows)==(16 if arm.startswith("random") else 1)
            r={k:np.mean([v[k] for v in rows]) for k in SCORES+COUNTS+EXTRA+SWAPS}
            stats.append(r)
            product.append(dict(arm=arm,product=p,**r))
        avg={k:(np.sum if k in COUNTS+SWAPS else np.mean)([r[k] for r in stats]) for k in stats[0]}
        delta=np.array([r["m14"]-next(i["m14"] for i in product if i["arm"]=="full8" and i["product"]==p)
                           for r,p in zip(stats,P,strict=True)])
        rem=(delta.sum()-delta)/5
        macro.append(dict(arm=arm,**avg,gap=delta.mean(),delete_min=rem.min(),delete_max=rem.max()))
        print(arm,*(round(avg[k],5) for k in "m14 m14_hit micro fp win same_patch used alert_cut_shift tail_shift".split()))
        metrics.append(metric("X04j","six-dev",arm,"m14",avg["m14"],"fraction","macro.csv"))
    table("macro.csv",macro)
    table("product.csv",product)
    table("observed.csv",results)
    table("bottle.csv",case)
    dump_metrics(metrics)
    save("summary.json",dict(parent=job,n=506,depth=23,arms=[r["arm"] for r in macro],
           note="Random per query per selected cell, 16 repeats. Cost is valid query/reference patch pairs per image, not timing."))


if __name__=="__main__":
    main()
