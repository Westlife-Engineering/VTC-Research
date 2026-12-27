"""DINO26b2. Cross-product supervision from synthetic centroids.

Validation on simulation excludes the current product and the current
parity of base index in all source products. Geometry seeds shared across
products cannot cross the split. Real images never supply training labels.
"""
import csv
import numpy as np
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.area import covered
from mapfusion.subpixel import SUB,move
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.pairs import gate,cutoff_law
from subpatch.features import N,TAPS,PENALTY,features,quantize,transfer
from subpatch.fixed import BUDGET


def load_product(job):
    cfg=read(job)
    assert cfg["side"]==280 and tuple(cfg["taps"])==TAPS
    meta=list(csv.DictReader(parent_file(job,"metadata.csv").open()))
    assert len(meta)==960
    base=np.array([int(m["base"]) for m in meta])
    assert np.array_equal(base,np.repeat(np.arange(16),60))
    for i,m in enumerate(meta):
        assert int(m["index"])==i and m["id"]==cfg["bases"][base[i]]
        assert int(m["site"])==(i//3)%20 and m["shape"]==cfg["shapes"][i%3]
    live=np.array([int(m["changed"])>0 for m in meta])
    def readout(name,cols):
        with np.load(parent_file(job,name+".npz")) as f:
            d={k:f[k] for k in f}
        assert all(sha(v.tobytes())==cfg[name][k]["digest"] for k,v in d.items())
        return d,features(d,cols,cfg["mu"],cfg["sd"])
    d,(ix,hand,x)=readout("edited",slice(2,3))
    assert np.array_equal(ix[:,0],np.array([int(m["target"]) for m in meta]))
    centers=np.array([[float(m["dy"]),float(m["dx"])] for m in meta])*N/1024
    y=centers-np.column_stack(np.divmod(ix[:,0],N))-.5
    assert (abs(y)<=.5).all()
    match=np.any(d["sites"][:,:2]==ix,axis=-1)
    _,(real,baseline,test)=readout("real",slice(0,2))
    return dict(y=y,x=x,hand=hand,live=live,base=base,test=test,real=real,baseline=baseline,
                match=match,meta=meta,cfg=cfg)


def simulation(sets,p):
    d=sets[p]
    results=dict(d["hand"])
    for fold in (0,1):
        eval_ix=d["base"]%2==fold
        pred=transfer(sets,p,fold,{})
        for k,v in pred.items():
            results.setdefault(k,np.zeros_like(v))[eval_ix]=v[eval_ix]
    tab=[]
    groups_={"all":np.ones(len(d["y"]),bool),"winner":d["match"],"absent":~d["match"]}
    groups_["edge"]=np.max(abs(d["y"]),axis=1)>.35
    for k in ("shape","strength","area","site"):
        a=np.array([r[k] for r in d["meta"]])
        for val in np.unique(a):
            groups_[k+"_"+val]=a==val
    raw={}
    for arm,v in results.items():
        action=quantize(v)
        raw[arm]=action
        offset=action/SUB
        truth=d["y"]
        for key,sub in groups_.items():
            idx=sub&d["live"]
            x,y=offset[idx],truth[idx]
            if not len(y):
                continue
            e=np.linalg.norm(x-y,axis=1)
            cov=(x-x.mean(0))*(y-y.mean(0))
            denom=x.std(0)*y.std(0)
            cor=cov.mean(0)/np.where(denom>1.e-10,denom,1.)
            tab.append(dict(product=p,arm=arm,group=key,n=len(e),
                mae=e.mean(),rmse=np.sqrt((e**2).mean()),within=(e<=.25).sum(),
                corr=cor.mean(),delta=(np.linalg.norm(y,axis=1)-e).mean(),bias=np.linalg.norm((x-y).mean(0))))
    np.savez_compressed(OUT/(p+".simulation.npz"),truth=d["y"],live=d["live"],match=d["match"],**raw)
    return tab


def real_inference(sets,p):
    d=sets[p]
    models={}
    predictions=transfer(sets,p,None,models)
    outputs=dict(**d["baseline"],**predictions)
    raw={"sites":d["real"]}
    for k,z in outputs.items():
        assert np.isfinite(z).all()
        raw[k+".value"]=z.reshape(-1,2,2)
        raw[k+".ix"]=move(d["real"],N,quantize(raw[k+".value"]))
    np.savez_compressed(OUT/(p+".model.npz"),**models)
    np.savez_compressed(OUT/(p+".pred.npz"),**raw)
    return {k:raw[k+".ix"] for k in outputs}


def evaluate(fixed,p,ids,locations):
    rows,h,g,refs=groups(p)
    assert ids==read(fixed,p+".json")["ids"]==[r["id"] for r in rows+h]
    with np.load(parent_file(fixed,p+".npz")) as f:
        tiny=f["tiny"]
        sizes=f["sizes"]
        x=f["280b12.score"]
        s=f["mean.score"]
        high=f["shape50.median.area"]
        for k in ("zero","median","warm"):
            np.testing.assert_array_equal(locations[k],f["280b12."+k+".ix"])
        check=f["280b12.median.area"]
    truth=[]
    for i in tiny:
        r=rows[i]
        y,col=mask_pixels(r["mask_path"],r["mask_sha256"])
        truth.append(1024*y+col)
    np.testing.assert_array_equal(sizes,list(map(len,truth)))
    cache={}
    def loc(i,ix):
        key=i,*ix
        if key not in cache:
            cache[key]=covered(ix,N*SUB,truth[i],BUDGET)
        return cache[key]
    areas={k:np.stack([loc(j,t) for j,t in enumerate(v[tiny])]) for k,v in locations.items()}
    assert np.array_equal(areas["median"],check)
    np.savez_compressed(OUT/(p+".areas.npz"),tiny=tiny,sizes=sizes,**areas)
    values,pmf=cutoff_law(s[g["neg"]])
    cuts=np.r_[max(s[:16]),values]
    alert=s[tiny]>cuts[:,None]
    call=gate(x[tiny],cuts[:,None],"r15")
    early=x[tiny]-1.5>cuts[:,None]
    assert np.array_equal(early,alert&~call)
    weighted=lambda v:(pmf@v[1:]).mean()
    rec=[]
    for k,v in areas.items():
        for j,a in enumerate(BUDGET):
            cnt=np.where(call,high[:,j],v[:,j])
            base=np.where(call,high[:,j],check[:,j])
            cover=cnt/sizes
            delta=(cnt-base)/sizes
            hit=alert&(cnt>0)
            half=alert&(cover>=.5)
            old=alert&(base>0)
            h0=alert&(2*base>=sizes)
            rec.append(dict(product=p,arm=k,area=a,n=len(tiny),alarm=alert[0].sum(),
                early=early[0].sum(),early_hit=(early[0]&hit[0]).sum(),
                early_half=(early[0]&half[0]).sum(),early_mass=(early[0]*cover[0]).sum(),
                joint=hit[0].sum(),half=half[0].sum(),capture=(cover[0]*alert[0]).mean(),
                up=(hit[0]&~old[0]).sum(),down=(old[0]&~hit[0]).sum(),
                half_up=(half[0]&~h0[0]).sum(),half_down=(h0[0]&~half[0]).sum(),
                m14_cover=weighted(alert*cover),m14_hit=weighted(hit),m14_half=weighted(half),
                m14_delta=weighted(alert*delta),m14_early=weighted(early),
                m14_early_gain=weighted(early*delta)))
    return rec


def aggregate(by):
    out=[]
    for k,a in dict.fromkeys((r["arm"],r["area"]) for r in by):
        z=[r for r in by if (r["arm"],r["area"])==(k,a)]
        assert [r["product"] for r in z]==list(P)
        d=dict(arm=k,area=a)
        for field in z[0]:
            if field in ("arm","product","area"):
                continue
            v=np.array([r[field] for r in z])
            d[field]=v.mean() if field.startswith("m14") or field=="capture" else v.sum()
            if field=="m14_delta":
                d.update(better=(v>1.e-12).sum(),worse=(v< -1.e-12).sum(),
                         loo_min=(v.sum()-v.max())/5,loo_max=(v.sum()-v.min())/5)
        d["early_cover"]=d["early_mass"]/d["early"]
        assert abs(d["m14_delta"]-d["m14_early_gain"])<1.e-12
        out.append(d)
    return out


def main():
    fixed,*sources=parents()[:7]
    index={read(j)["product"]:j for j in sources}
    assert set(index)==set(P)
    sets={p:load_product(index[p]) for p in P}
    detached=[r for p in P for r in sets[p]["cfg"]["bases"]]
    assert len(set(detached))==96 and not set(detached)&{i for p in P for i in sets[p]["cfg"]["ids"]}
    sims=[]
    locations={}
    for p in P:
        expired()
        sims+=simulation(sets,p)
        locations[p]=real_inference(sets,p)
        print("predicted",p,flush=True)
    sim=[]
    for (arm,group) in dict.fromkeys((r["arm"],r["group"]) for r in sims):
        if group.startswith("site_"):
            continue
        a=[r for r in sims if (r["arm"],r["group"])==(arm,group)]
        n=sum(r["n"] for r in a)
        sim.append(dict(arm=arm,group=group,n=n,mae=sum(r["n"]*r["mae"] for r in a)/n,
                rmse=np.sqrt(sum(r["n"]*r["rmse"]**2 for r in a)/n),
                within=sum(r["within"] for r in a)/n,corr=np.mean([r["corr"] for r in a]),
                delta=sum(r["n"]*r["delta"] for r in a)/n))
    table("simulation.csv",sims)
    table("synthetic.csv",sim)
    by=[r for p in P for r in evaluate(fixed,p,sets[p]["cfg"]["ids"],locations[p])]
    overall=aggregate(by)
    table("by.csv",by)
    table("macro.csv",overall)
    dump_metrics([metric("DINO26b2","six-dev",d["arm"]+".a"+str(d["area"]),"m14_cover",
                         d["m14_cover"],"ratio","macro.csv") for d in overall])
    save("summary.json",dict(fixed=fixed,index=index,penalty=PENALTY,areas=BUDGET,
        label="Active source-pixel centroid minus original patch center, as fraction of patch width.",
        synthetic="Five products, disjoint template parity across all products. No source shares target template seed.",
        real="All synthetic examples from other five products. Top 2 original sites. Only adjust early-stop centroids.",
        n=sum(len(d["y"]) for d in sets.values()),inactive=sum(int((~d["live"]).sum()) for d in sets.values()),
        weights="Equal product for capture and m14. Pooled early_cover. Deltas relative to neighborhood median."))


if __name__=="__main__":
    main()
