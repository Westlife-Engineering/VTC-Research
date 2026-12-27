"""L08. Distinguish first-gate coverage, loss from missing context and stale outside readout."""
import numpy as np
from common import paired,parent_file,read_jsonl,sha,PRODUCTS,EXPAND
from scorecard import parents,read,save,table
from support.area import score
from support.score import bootstrap,compare,changes
from evidence.verify import groups,mask_cells
from windows.policies import normalize,routes,scaling,selected
from vision.analyze import reduce


def load(run):
    c=read(run,"protocol.json")
    p=c["product"]
    assert not c["pilot"]
    rows,h,g,refs=groups(p)
    assert c["references"]==[r["id"] for r in refs] and c["ids"]==[r["id"] for r in rows+h]
    pred=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(pred,rows+h)
    maps=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert np.isfinite(maps).all() and maps.shape==(len(pred),len(c["channels"]),576)
    assert all(r["sha"]==sha(x.tobytes()) for r,x in zip(pred,maps,strict=True))
    values=dict(zip(c["channels"],maps.transpose(1,0,2),strict=True))
    cells=np.array(read(c["source"],"protocol.json")["image_cells"])
    def rank(x):
        return np.argsort(-np.sort(x[:,cells],axis=-1)[:,:,-2:].mean(-1),axis=-1,kind="stable")
    order=rank(values["8"])
    assert np.array_equal(np.sort(order[:,:9],axis=1),np.array([r["ids"] for r in pred]))
    selectors=routes(rows+h,order,seeds=1)
    selectors.update(upper16=rank(values["16"]),upper23=rank(values["23"]))
    masks={k:selected(r,cells,9) for k,r in selectors.items()}
    assert all(np.array_equal(values[f"{m}.{k}"]>-10,masks["heat"]) for m in c["context"] for k in (16,23))
    return p,rows,h,g,values,masks,c


def proposals(x,masks,c):
    for k in ("8","15","16","23"):
        yield "fixed."+k,x[k]
    for name,m in masks.items():
        yield name+".ideal",np.where(m,x["23"],-10.)
    for k in ("8","15"):
        yield "heat.only."+k,np.where(masks["heat"],x[k],-10.)
    early=normalize(x["8"])
    for context in c["context"]:
        for layer in ("16","23"):
            key=context+"."+layer
            z=x[key]
            yield key+".only",z
            loc,span=scaling(x[layer])
            yield key+".mix",np.where(masks["heat"],(z.astype(float)-loc)/span,early)


def coverage(x,rows,p,g,masks,counts):
    pos=g["pos"]
    tiny=g["tiny"][pos]
    ranked=np.argsort(-x["23"],axis=1,kind="stable")[:,:6]
    result=[]
    for name,mask in masks.items():
        recall=np.take_along_axis(mask,ranked,axis=1).sum(1)
        cnt=(mask[pos]*counts).sum(1)
        dev=np.r_[g["neg"],pos]
        result.append(dict(product=p,route=name,n=len(dev),n_tiny=int(tiny.sum()),all_six=int((recall[dev]==6).sum()),
                           top6=int(recall[dev].sum()),tiny_top6=int(recall[pos[tiny]].sum()),
                           tiny_hit=int((cnt[tiny]>0).sum()),tiny_cover=float((cnt[tiny]/counts[tiny].sum(1)).sum())))
    return result


def aggregate(products,names):
    allrows=[]
    for name in names:
        rpt=[r for r in products if r["arm"]==name]
        assert len(rpt)==6
        d=dict(arm=name)
        for k in "n_tiny n_pos n_neg n near_n micro tp fp win tie near_win near_tie tiny_hit tiny_hit_alert null".split():
            d[k]=sum(r[k] for r in rpt)
        for k in "auc_all tiny_roc05 tiny_pixel".split():
            d[k]=float(np.mean([r[k] for r in rpt]))
        print(name,*[round(d[k],4) for k in ("auc_all","micro","fp","tiny_roc05","win","near_win","tiny_hit")])
        allrows.append(d)
    return allrows


def main():
    sources={}
    samples={}; report=[]; covered=[]; err=[]
    for run in parents():
        p,rows,h,g,x,mask,c=load(run)
        assert p not in sources
        sources[p]=run
        samples[p]={}
        for variant,t in read(run)["stats"].items():
            err.append(dict(product=p,n=len(rows+h),variant=variant,**t))
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        covered.extend(coverage(x,rows,p,g,mask,counts))
        raw={}
        for key,arr in proposals(x,mask,c):
            r,s=score(p,672,rows,g,counts,arr,key,6)
            report.append(r)
            samples[p][key]=s
            raw[key]=reduce(arr,6).tolist()
        save(p+".json",dict(ids=c["ids"],values=raw,scales={k:scaling(x[k]) for k in ("8","16","23")}))
    assert set(sources)==set(PRODUCTS+EXPAND)
    names=list(samples[PRODUCTS[0]])
    table("products.csv",report)
    table("errors.csv",err)
    table("coverage.csv",covered)
    total=aggregate(report,names)
    table("all.csv",total)
    contrasts=[]
    for base in ["fixed.8","fixed.15","fixed.23","heat.ideal"]:
        effects={p:{k:compare(x[k],x[base]) for k in names} for p,x in samples.items()}
        ci=bootstrap(effects,names)
        for key in names:
            diff={k:np.concatenate([z[key][k] for z in effects.values()]) for k in samples[PRODUCTS[0]][key]}
            contrasts.append(dict(arm=key,vs=base,**changes(diff),**ci[key]))
    table("paired.csv",contrasts)
    save("summary.json",dict(index=sources,rows=total,scope="development only"))


if __name__=="__main__":
    main()
