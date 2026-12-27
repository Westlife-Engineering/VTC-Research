"""D36g. Does the earlier report need a second peak search or just 18 other rows?"""
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from depthbudget.design import Arm,data,derive,shapes
from evidence.verify import groups,mask_pixels
from mapfusion.subpixel import move,SUB
from phasegrid.score import split
from reviewpath.cpu import Review
from scorecard import parents,read,table
from semanticpair.review_local import joined
from smalltower.score import load,TAPS,SUPPORT
from subpatch.features import quantize
from subpatch.online import neighborhoods


def make(p,side,job,run,params,ids,raw,pair,where):
    tags={j:f"{side}.far32.{j}" for j in (11,12)}
    sl=slice(16,len(ids))
    assert read(run,"design.json")["ids"][:len(ids)]==ids
    full=load(run,"half",side)[sl,:,SUPPORT.index("global")]
    n=side//14
    tab=neighborhoods(n)
    index={}
    with np.load(parent_file(job,f"{p}.{side}.npz")) as f:
        for j,k in tags.items():
            index[j]=f["features"][:,f["tags"].tolist().index(k)]
    coords={}
    for j,k in tags.items():
        ref=raw[k][:16]
        z=(split(full[:,TAPS.index(j)],side).astype(float)-ref.mean())/ref.std()
        for depth,label in tags.items():
            ix=pair[label][sl]
            v=z[np.arange(len(ix))[:,None,None],tab[ix]]
            inputs=joined(index[depth].reshape(-1,384),v)
            delta=quantize((inputs@params[0]+params[1]).reshape(-1,2,2))
            out=move(ix,n,delta)
            if depth==j:
                np.testing.assert_array_equal(out,where[k])
            coords[depth,j]=out
    a,b=(pair[k][sl] for k in tags.values())
    same=(np.sort(a,axis=1)==np.sort(b,axis=1)).all(1)
    return coords,same


def main():
    job,exchange,quality=parents()[:3]
    cfg=read(job)
    assert read(exchange)["source"]==quality and read(quality)["source"]==job
    curve=read(read(cfg["source"])["curve"])["index"]
    fit=read(cfg["job"])["fit"]
    with parent_file(exchange,"swaps_by.csv").open() as f:
        checks={(r["product"],int(r["side"]),int(r["report"])):r for r in csv.DictReader(f)
                if r["judge"]=="12" and r["key"]=="far32"}
    engine=Review()
    rows=[]
    for p in P:
        dev=groups(p)[0][16:]
        ids,raw,pair,where=data(p,job)
        assert ids[16:]==[r["id"] for r in dev]
        tiny=np.array([i for i,r in enumerate(dev) if r["tiny"]])
        neg=np.array([i for i,r in enumerate(dev) if not r["label"]])
        masks=[]
        for i in tiny:
            r=dev[i]
            y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
            masks.append(y*1024+x)
        with np.load(parent_file(fit,p+".models.npz")) as f:
            params=f["VH.weight"],f["VH.bias"]
        for s in (588,672,784):
            expired()
            n=s//14*SUB
            pts,same=make(p,s,job,curve[p][str(s)],params,ids,raw,pair,where)
            _,mass,_,_,flag,_=derive(Arm(s,12,"far32"),raw,neg)
            yes=flag[:,tiny]
            for rule in ("circle","inverse"):
                ratios={}
                for tag,loc in pts.items():
                    cov=[]
                    for v,i in zip(masks,tiny,strict=True):
                        c=loc[i]
                        mode=shapes(c,n) if rule=="inverse" else "circle"
                        pixels=engine(c,n,mode)
                        cov.append(np.isin(pixels,v,assume_unique=True).sum()/len(v))
                    ratios[tag]=np.array(cov)*yes
                base=ratios[12,12]>=.5
                for (peak,local),ratio in ratios.items():
                    now=ratio>=.5
                    for scope in ("all","same","different"):
                        keep=np.ones(len(tiny),bool) if scope=="all" else same[tiny]==(scope=="same")
                        ok=now&keep
                        row=dict(product=p,side=s,rule=rule,scope=scope,peak=peak,local=local,
                            n=keep.sum(),micro=(yes[0]&keep).sum(),half=ok[0].sum(),
                            up=(ok[0]&~base[0]).sum(),down=(keep&base[0]&~ok[0]).sum(),
                            m14_half=mass@ok[1:].mean(1),m14_cover=mass@(ratio[1:]*keep).mean(1))
                        if rule=="inverse" and peak==local and scope=="all" and s!=672:
                            prev=checks[p,s,peak]
                            assert row["half"]==int(prev["half"]) and np.isclose(row["m14_half"],float(prev["m14_half"]))
                        rows.append(row)
            print(p,s,len(rows),flush=True)
    tags=("side","rule","scope","peak","local")
    summaries=[]
    for spec in dict.fromkeys(tuple(v[k] for k in tags) for v in rows):
        group=[v for v in rows if tuple(v[k] for k in tags)==spec]
        assert len(group)==6
        row=dict(zip(tags,spec,strict=True))
        for k in group[0]:
            if k!="product" and k not in tags:
                row[k]=(np.mean if k.startswith("m14") else np.sum)([v[k] for v in group])
        summaries.append(row)
    table("by.csv",rows)
    table("summary.csv",summaries)
    save("summary.json",dict(source=job,exchange=exchange,quality=quality,arms=len(summaries),
        note="Within-stratum m14 contributions divide by all product tiny positives."))

if __name__=="__main__":
    main()
