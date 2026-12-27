"""ALIAS4. A paired 2 x 2 background-residual crossing and two energy controls."""
import csv
import numpy as np
from common import OUT, expired, parent_file, save, sha
from phasegrid.score import split
from samplingnull.tower import TAP,HIGH
from samplingnull.intervention import DOMAINS,TESTS
from samplingnull.cross import SITES
from samplingnull.score import evaluate,areas,P,N,S
from scorecard import parents,read,table,metric,dump_metrics

ORDER = ("constant+","scramble+","constant-","scramble-")


def study(run,p):
    meta = read(run)
    assert meta["product"]==p and meta["arms"]==[list(v) for v in TESTS]
    assert meta["tap"]==list(TAP) and meta["sites"]==list(SITES)
    clean = np.load(parent_file(run,"clean.npy"),allow_pickle=False)
    d = np.load(parent_file(run,"changes.npy"),allow_pickle=False,mmap_mode="r")
    assert list(d.shape)==meta["shape"] and clean.shape==(16,3,len(TAP),N*N//4,4)
    records = list(csv.DictReader(parent_file(run,"checks.csv").open()))
    geom = np.load(parent_file(meta["geometry"],"plans.npy"),allow_pickle=False)
    assert len(records)*2==meta["processed"]
    assert len(records)==np.prod(d.shape[:4])
    power = np.empty((*d.shape[:4],2),float)
    sat = np.empty_like(power)
    for ix,r in zip(np.ndindex(*d.shape[:4]),records,strict=True):
        i,k,j,t = ix
        assert meta["ids"][i]==r["id"] and int(r["problem"])==SITES[k]
        assert r["polarity"]=="+-"[j] and t==int(r["arm"]) and sha(d[ix].tobytes())==r["distance"]
        power[ix] = (int(r["e_line"]),int(r["e_ctrl"]))
        sat[ix] = (int(r["clip_line"]),int(r["clip_ctrl"]))
    assert np.isfinite(d).all()
    result = {}
    for t,(bg,res,method) in enumerate(TESTS):
        expired()
        field = "resize" if bg=="scale" else "crop"
        mask,zone = areas(geom[:,SITES],field)
        modes = ("far32","g2") if bg=="scale" else ("far32","source32","g2")
        z = np.concatenate((clean[:,DOMAINS.index(bg),None],d[:,:,:,t].reshape(
                           16,len(SITES)*4,len(TAP),N*N//4,4)),axis=1)
        for j,tap in enumerate(TAP):
            maps = split(z[:,:,j].reshape(-1,N*N//4,4),HIGH).reshape(16,-1,N*N)
            for op in modes:
                k = ".".join([bg,res,method,str(tap),op])
                result[k] = evaluate(maps,mask,zone,op,ORDER)
        if method=="common" or (bg==res=="crop"):
            assert np.array_equal(power[:,:,:,t,0],power[:,:,:,t,1])
    np.savez_compressed(OUT/(p+".npz"),power=power,sat=sat,
                       **{k+"."+s:x for k,values in result.items() for s,x in values.items()})
    save(p+".json",dict(ids=meta["ids"],meta=run,geometry=meta["geometry"],order=ORDER))
    return result,power,sat


def compare(out):
    measures = {}
    for prefix in ("local","global"):
        for field in ("score","p"):
            a = out[prefix+"_"+field]
            u,v = a[...,1::2],a[...,2::2]
            if field=="p":
                measures.update({prefix+"_"+n:d for n,d in dict(
                    gain=u-v,line=u,control=v,clean=np.broadcast_to(a[...,:1],u.shape)).items()})
                if prefix=="global":
                    measures["joint_gain"] = u*out["hit"][...,1::2]-v*out["hit"][...,2::2]
            else:
                measures.update({prefix+"_"+n:d for n,d in dict(
                    win=u>v,tie=u==v,margin=u-v,triple=u>np.maximum(v,a[...,:1])).items()})
    return {k:v.mean((1,2)) for k,v in measures.items()}


def ci(record,field,v,count):
    record[field] = v.mean()
    if field.endswith(("win","margin","gain")):
        boot = np.einsum("ij,kij->k",v,count)/96
        record[field+"_lo"],record[field+"_hi"] = np.percentile(boot,[2.5,97.5])
        record[field+"_products"] = (v.mean(1)>0).sum() if not field.endswith("win") else (v.mean(1)>.5).sum()


def main():
    index = {read(j)["product"]:j for j in parents()[:6]}
    results = []
    for p in P:
        results.append(study(index[p],p))
    energy = np.stack([v for _,v,_ in results])
    clip = np.stack([v for _,_,v in results])
    strength = []
    for j,(bg,res,method) in enumerate(TESTS):
        x,y = energy[...,j,0],energy[...,j,1]
        r = abs(x-y)/np.maximum(1,np.maximum(x,y))
        strength.append(dict(bg=bg,res=res,method=method,n=x.size,line=x.mean(),ctrl=y.mean(),
                        higher=(x>y).mean(),median_diff=np.median(r),max_abs=abs(x-y).max(),
                        max_fraction=r.max(),p95=np.percentile(r,95),zero=((x==0)|(y==0)).sum(),
                        clipped=(clip[...,j,:]>0).sum(),clipped_values=clip[...,j,:].sum()))
    rng = np.random.default_rng(78413)
    count = np.stack([rng.multinomial(16,np.full(16,1/16),size=S) for _ in P],axis=1)
    macro = []
    by = []
    values = {}
    for key in results[0][0]:
        expired()
        rows = [compare(d[key]) for d,en,s in results]
        bg,res,method,tap,op = key.split(".")
        header = dict(arm=key,bg=bg,res=res,method=method,tap=tap,op=op)
        m = dict(**header,bases=96,pairs=768)
        vals = {}
        for f in rows[0]:
            vals[f] = np.stack([row[f] for row in rows])
            ci(m,f,vals[f],count)
        values[key] = vals
        macro.append(m)
        if op!="g2":
            for p,r in zip(P,rows,strict=True):
                by.append(dict(**header,product=p,**{k:x.mean() for k,x in r.items()}))
    effects = []
    for tap in TAP:
        for op in ("far32","source32","g2"):
            contrasts = {
               "blur_residual_native_background":("crop.blur.native","crop.crop.native"),
               "blur_residual_blur_background":("blur.blur.native","blur.crop.native"),
               "blur_background_native_residual":("blur.crop.native","crop.crop.native"),
               "blur_background_blur_residual":("blur.blur.native","crop.blur.native"),
               "both":("blur.blur.native","crop.crop.native"),
               "blur_l2":("blur.blur.l2","blur.blur.native"),
               "blur_common":("blur.blur.common","blur.blur.native")}
            if op!="source32":
                contrasts.update(scale_l2=("scale.scale.l2","scale.scale.native"),
                                 scale_common=("scale.scale.common","scale.scale.native"),
                                 geometry=("scale.scale.native","blur.blur.native"))
            for k,(a,b) in contrasts.items():
                d = dict(effect=k,first=a,second=b,tap=tap,op=op)
                x,y = [values[f"{h}.{tap}.{op}"] for h in (a,b)]
                for f in ("global_gain","local_gain","global_margin","local_margin","joint_gain"):
                    ci(d,f,x[f]-y[f],count)
                effects.append(d)
    for k,data in (("power",strength),("macro",macro),("product",by),("effects",effects)):
        table(k+".csv",data)
    dump_metrics([metric("ALIAS4","six-trainfit",r["arm"],"global_gain",r["global_gain"],"difference","macro.csv") for r in macro])
    save("summary.json",dict(index=index,arms=TESTS,tap=TAP,bases=96,sites=SITES,order=ORDER,
        experiment="No changes to low-resolution evidence. High observations and composites only.",
        order_delta="Within treatment line minus scramble, then first minus second.",
        n_queries=sum(read(i)["processed"] for i in index.values()),
        aligned=sum(read(i)["exact"] for i in index.values()),
        measure="Probability strictly beating 14/15 other clean normals. Supports match the treated background.",
        interval="4096 within-product paired base bootstrap draws, conditional on the observed clean scores."))


if __name__=="__main__":
    main()
