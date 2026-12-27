"""Z03. Compare exact source-area mass and patch counts after nonuniform sampling."""
import csv
import numpy as np
from common import auc,expired,save,sha,parent_file,read_jsonl,paired
from evidence.verify import mask_pixels,mask_cells
from scale.score import alerts
from scorecard import metric,parents,read,roc_weights,table,dump_metrics
from warp.geometry import ARMS,P
from warp.measure import D,samples
from warp.raster import cells


def load(run,geometry):
    cfg=read(run)
    model=cfg["model"]
    assert cfg["geometry"]==geometry and cfg["layers"]==list(D) and cfg["uniform_unchanged"]==602
    log=read_jsonl(parent_file(run,"predictions.jsonl"))
    assert len(log)==cfg["n"]==602*len(ARMS)
    digest={(r["id"],r["arm"]):r["pixels"] for r in log}
    assert len(digest)==len(log)
    data={}
    for p in P:
        r,rows=samples(p)
        index=cfg["index"][p]
        assert index["ids"]==[v["id"] for v in rows]
        for key in ARMS:
            rec=[r for r in log if r["product"]==p and r["arm"]==key]
            paired(rec,rows)
            x=np.load(parent_file(run,index["maps"][key]),allow_pickle=False)
            assert x.shape==(len(rows),len(D),196) and np.isfinite(x).all()
            assert all(q["maps"]==sha(y.tobytes()) for q,y in zip(rec,x,strict=True))
            data[p,key]=x
    return model,digest,data


def labels(rows):
    pos=np.array([i for i,v in enumerate(rows) if v["label"]])
    neg=np.array([i for i,v in enumerate(rows) if not v["label"] and v["role"]=="dev"])
    tiny=np.array([rows[i]["tiny"] for i in pos],bool)
    assert len(pos)+len(neg)==len(rows)-16 and pos.min()>=16
    return pos,neg,tiny


def project(rows,g):
    edges,area=cells(g)
    center=[]; density=[]; counts=[]
    for v in rows:
        assert v["role"]=="dev" and v["label"]
        y,x=mask_pixels(v["mask_path"],v["mask_sha256"])
        assert len(y)==v["mask_pixels"]>0 and (len(y)*400<1024**2)==bool(v["tiny"])
        a,b=(y+.5)/1024,(x+.5)/1024
        center.append(max(abs(a.mean()-.5),abs(b.mean()-.5))<=.25)
        density.append((g[0,y//4]*g[1,x//4]).mean())
        iy,ix=[np.searchsorted(e,c,side="right")-1 for e,c in zip(edges,(a,b),strict=True)]
        assert min(iy.min(),ix.min())>=0 and max(iy.max(),ix.max())<14
        counts.append(np.bincount(iy*14+ix,minlength=196))
    return area,np.stack(counts),np.array(center),np.array(density)


def score(x,area,method):
    order=np.argsort(-x,axis=1,kind="stable")
    ranked=area[order]
    if method=="area":
        before=np.cumsum(ranked,axis=1)-ranked
        w=np.clip((.01-before)/ranked,0,1)
        assert abs((w*ranked).sum(1)-.01).max()<1e-11
        score=(np.take_along_axis(x,order,axis=1)*ranked*w).sum(1)/.01
    else:
        assert method=="top2"
        w=np.zeros_like(ranked);w[:,:2]=1
        score=np.take_along_axis(x,order[:,:2],axis=1).astype(float).mean(1)
    weights=np.zeros_like(w)
    np.put_along_axis(weights,order,w,axis=1)
    return score,weights


def measure(x,area,method,counts,pos,neg,tiny,uniform):
    z,w=score(x,area,method)
    if uniform:
        # Avoid roundoff at the uniform cell boundaries.
        z0,w0=score(x,np.full(196,1/196),method)
        assert abs(z0-z).max()<1e-12 and abs(w0-w).max()<1e-12
        z,w=z0,w0
    alarm=z>max(z[:16])
    dev=np.r_[pos,neg]
    y=np.r_[np.ones(len(pos)),np.zeros(len(neg))]
    t=pos[tiny]
    u=roc_weights(z,neg)
    wins=z[t,None]>z[neg]
    m=alerts(wins,14)
    cover=((counts*w[pos]).sum(1)/counts.sum(1))[tiny]
    hit=cover>0
    sizes=w[dev]@area
    support=(w[dev]>0).sum(1)
    rec=dict(n_pos=len(pos),n_neg=len(neg),n_tiny=len(t),tp=int(alarm[pos].sum()),micro=int(alarm[t].sum()),
             fp=int(alarm[neg].sum()),m14=m.mean(),tiny_roc05=u[t].mean(),auc_all=auc(z[dev],y),
             all_roc05=u[pos].mean(),tiny_cov=cover.mean(),m14_cov=(m*cover).mean(),
             support_hit=int(hit.sum()),support_n=support.mean(),area=sizes.mean(),single=int((support==1).sum()),
             area_min=sizes.min(),area_max=sizes.max(),cut=max(z[:16]))
    detail=dict(m14=m,roc05=u[t],micro=alarm[t],tp=alarm[pos],fp=alarm[neg],wins=wins,cover=cover,hit=hit)
    return rec,detail,z


def paired_stats(a,b):
    d={}
    for k in ("micro","fp","tp","hit"):
        d[k+"_up"]=int((~a[k]&b[k]).sum())
        d[k+"_down"]=int((a[k]&~b[k]).sum())
    both=alerts(a["wins"]&b["wins"],14)
    d.update(m14_up=(b["m14"]-both).sum(),m14_down=(a["m14"]-both).sum())
    return d


def aggregate(rows,fields,means,sums):
    groups={}
    for v in rows:
        groups.setdefault(tuple(v[k] for k in fields),[]).append(v)
    output=[]
    for label,q in groups.items():
        assert len(q)==6 and {v["product"] for v in q}==set(P)
        r=dict(zip(fields,label,strict=True))
        for k in sums:
            r[k]=sum(v[k] for v in q)
        for k in means:
            scores=np.array([v[k] for v in q])
            r[k]=scores.mean()
            if k in ("delta_m14","delta_tiny_roc05"):
                drop=(scores.sum()-scores)/5
                r[k+"_min"],r[k+"_max"]=drop.min(),drop.max()
                r[k+"_positive"]=int(sum(scores>1e-12))
        output.append(r)
    return output


def main():
    geometry,s02,cost,*runs=parents()
    assert len(runs)==2 and read(cost)["geometry"]==geometry
    with parent_file(s02,"product.csv").open() as f:
        old={(v["product"],v["arm"]):v for v in csv.DictReader(f)}
    maps={}
    digests=None
    for run in runs:
        model,values,current=load(run,geometry)
        if digests is None:
            digests=values
        assert values==digests
        maps[model]=current
    assert set(maps)=={"3B","7B"}
    events=read_jsonl(parent_file(cost,"events.jsonl"))
    assert len(events)==3216
    assert all(digests[v["id"],"stable" if v["arm"]=="stable" else "uniform"]==v["pixels"] for v in events)
    grid=read(geometry,"grid.json")
    quality,changes,strata,alloc=[],[],[],[]
    checks=0
    targets=0
    for p in P:
        expired()
        _,rows=samples(p)
        pos,neg,tiny=labels(rows)
        selected=[rows[i] for i in pos]
        geo={k:project(selected,np.array(grid[p][k])) for k in ARMS}
        assert np.array_equal(geo["uniform"][1],mask_cells(selected,14))
        center=geo["stable"][2][tiny]
        dense=geo["stable"][3][tiny]>1.
        parts=dict(center=center,outer=~center,dense=dense,sparse=~dense)
        for name,(_,_,_,density) in geo.items():
            for label,mask in {"all":np.ones_like(center),**parts}.items():
                v=density[tiny][mask]
                alloc.append(dict(product=p,arm=name,region=label,n=len(v),mass=v.sum(),higher=int((v>1+1e-10).sum())))
        for model,data in maps.items():
            output={}
            for i,depth in enumerate(D):
                for method in ("area","top2"):
                    base=dict(product=p,model=model,depth=depth,readout=method)
                    stats={}
                    for key in ARMS:
                        mat=data[p,key][:,i]
                        area,counts,_,_=geo[key]
                        val,ev,z=measure(mat,area,method,counts,pos,neg,tiny,key=="uniform")
                        output[f"{depth}.{method}.{key}"]=z.tolist()
                        quality.append(dict(**base,arm=key,**val))
                        stats[key]=val,ev
                        if key=="uniform":
                            suffix="free100" if method=="area" else "k2"
                            prior=old[p,f"{model}.b{depth}.g392.src392.{suffix}"]
                            for k in ("n_pos","n_neg","n_tiny","tp","fp","micro","m14","tiny_roc05","auc_all","tiny_cov","m14_cov","cut"):
                                assert abs(float(prior[k])-val[k])<1.e-10,(model,p,method,k,prior[k],val[k])
                            checks+=1
                        targets+=1
                        if depth==20 and method=="area":
                            for label,mask in parts.items():
                                vals={k:ev[k][mask].sum() for k in ("m14","roc05","cover","micro","hit")}
                                strata.append(dict(**base,arm=key,region=label,n=int(mask.sum()),**vals))
                    for lhs,rhs in [("uniform",v) for v in ARMS[1:]]+[(v,"stable") for v in ARMS if v not in ("uniform","stable")]:
                        oldval,a=stats[lhs]
                        newval,b=stats[rhs]
                        delta={"delta_"+k:newval[k]-oldval[k] for k in ("m14","tiny_roc05","auc_all","all_roc05","tiny_cov","m14_cov")}
                        changes.append(dict(**base,left=lhs,right=rhs,**paired_stats(a,b),**delta))
            save(f"{model}-{p}.json",dict(ids=[r["id"] for r in rows],scores=output))
    assert checks==72 and targets==432
    keys=("model","depth","readout")
    means=("m14","tiny_roc05","auc_all","all_roc05","tiny_cov","m14_cov","support_n","area")
    sums=("n_pos","n_neg","n_tiny","tp","micro","fp","support_hit","single")
    macro=aggregate(quality,(*keys,"arm"),means,sums)
    for r in macro:
        assert (r["n_pos"],r["n_neg"],r["n_tiny"])==(275,231,213)
    deltas=tuple("delta_"+k for k in means[:6])
    effects=aggregate(changes,(*keys,"left","right"),deltas,tuple(k for k in changes[0] if k.endswith(("_up","_down"))))
    totals=aggregate(strata,(*keys,"arm","region"),(),("n","m14","roc05","cover","micro","hit"))
    density=aggregate(alloc,("arm","region"),(),("n","mass","higher"))
    for row in totals:
        for k in ("m14","roc05","cover"):
            row[k] /= row["n"]
    for row in density:
        row["mean_density"]=row["mass"]/row["n"]
    for filename,items in [("quality",quality),("changes",changes),("macro",macro),("effects",effects),
                           ("strata",strata),("region",totals),("density",density),("allocation",alloc)]:
        table("z03-"+filename+".csv",items)
    metrics=[]
    for r in effects:
        if r["depth"]==20 and r["readout"]=="area":
            print(r["model"],r["left"],r["right"],*(round(r[k],4) for k in ("delta_m14","delta_m14_min","delta_m14_max","delta_tiny_roc05","delta_tiny_cov")))
            metrics.append(metric("Z03","six-dev",".".join(r[k] for k in ("model","left","right")),
                                  "m14_delta",r["delta_m14"],"fraction","z03-effects.csv"))
    dump_metrics(metrics)
    save("summary.json",dict(geometry=geometry,baseline=s02,cost=cost,inputs=runs,checks=checks,targets=targets,
                             events_verified=len(events),products=P,n=506,primary="7B b20 area stable vs uniform",
                             strata="Pooled tiny by projected centroid and stable density versus one",
                             caution="Positive cover means any weighted support, not actual overlap probability."))


if __name__=="__main__":
    main()
