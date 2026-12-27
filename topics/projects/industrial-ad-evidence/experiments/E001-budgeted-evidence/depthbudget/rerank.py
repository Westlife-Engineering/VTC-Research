"""D36h verification. Rebuild the B11 restricted search with DINO3a dense distances."""
import csv
from collections import defaultdict
import numpy as np
from accelerated.verify import exclusive
from common import expired,save,parent_file,read_jsonl,sha
from contrast.score import P
from depthbudget.design import data,shapes,derive
from depthbudget.reuse import VIEWS,ARMS,B11,B12
from evidence.verify import groups,mask_pixels
from mapfusion.audit import paired,summarize
from mapfusion.subpixel import move,SUB
from peakspace.peaks import select
from phasegrid.score import split
from reviewpath.audit import pairs
from scorecard import parents,read,table
from semanticpair.review_local import joined
from smalltower.score import load,TAPS,SUPPORT
from smalltower.stream import cycle
from subpatch.features import quantize
from subpatch.online import neighborhoods

N=56
K=56*SUB


def recover(p,run,job,ids,raw,pair,where,errors):
    cfg=read(job)
    source=read(read(cfg["source"])["curve"])["index"][p]["784"]
    assert read(source,"design.json")["ids"][:len(ids)]==ids
    dense=load(source,"half",784)[16:len(ids),:,SUPPORT.index("global")]
    rawfield={j:dense[:,TAPS.index(j)].reshape(len(ids)-16,-1) for j in VIEWS}
    fields={}
    for j,k in ((11,B11),(12,B12)):
        v=split(dense[:,TAPS.index(j)],784)
        z=raw[k][:16]
        fields[j]=(v.astype(float)-z.mean())/z.std()
    fit=read(cfg["job"])["fit"]
    with np.load(parent_file(fit,p+".models.npz")) as f:
        w,bias=f["VH.weight"],f["VH.bias"]
    with np.load(parent_file(job,p+".784.npz")) as f:
        old=f["features"][:,[f["tags"].tolist().index(k) for k in (B11,B12)]]
    tab=neighborhoods(N)
    perm=split(np.arange(N*N).reshape(1,28**2,4),784)[0].argsort()
    loc=[];feat=[];count=[];scores=[]
    with np.load(parent_file(run,p+".npz")) as f:
        for i in range(len(ids)-16):
            row=lambda tag:f[str(i)+"."+tag]
            sites=row("sites")
            feats=row("features")
            # D36b normalizes 3136 rows before selection. The post-run
            # reconstruction normalizes eight rows. Accept adjacent fp16 only,
            # still require exact positions and every pixel hash below.
            a,b=feats[:2],old[i]
            assert a.dtype==b.dtype==np.float16
            np.testing.assert_array_equal(np.nextafter(a,b),b)
            errors["b3_entries"]+=a.size
            errors["b3_different"]+=int((a!=b).sum())
            errors["b3_max"]=max(errors["b3_max"],float(abs(a-b).max()))
            np.testing.assert_array_equal(sites[:2],[pair[B11][16+i],pair[B12][16+i]])
            rows=row("rows");short=row("subset");values=row("values")
            assert len(rows) in (64,256,N*N) and len(np.unique(rows))==len(rows)
            assert len(np.unique(short))==16 and np.isin(short,rows).all()
            errors["values"]=max(errors["values"],abs(values-rawfield[12][i,rows]).max())
            assert errors["values"]<3.e-6
            keep=np.isin(rows,short)
            assert values[keep].min()>=values[~keep].max()
            assert np.isin(sites[1],perm[rows]).all()
            selected=[]
            for h,cand in enumerate((rows,short),2):
                d=np.full((1,N*N),-1.)
                d[0,perm[cand]]=rawfield[11][i,cand]
                alt=select(d,N,"far32")
                np.testing.assert_array_equal(sites[h],alt.positions[0])
                selected.append(alt.score[0])
            loc.append(sites);feat.append(feats);count.append(len(rows));scores.append(selected)
    loc=np.array(loc);feat=np.array(feat)
    centers={}
    for j in (11,12):
        ix=loc
        z=fields[j][np.arange(len(loc))[:,None,None,None],tab[ix]]
        x=joined(feat.reshape(-1,384),z)
        shift=quantize((x@w+bias).reshape(-1,4,2,2))
        centers[j]=move(loc,N,shift)
    np.testing.assert_array_equal(centers[11][:,0],where[B11])
    np.testing.assert_array_equal(centers[12][:,1],where[B12])
    return loc,centers,np.array(count),np.array(scores)


def view(arm):
    index=0 if arm.startswith("full") or arm=="fixed11" else (2 if arm.startswith("reuse")
              else 3 if arm.startswith("short") else 1)
    return index,11 if arm.endswith("11") else 12


def confirm(v,arm,choice,raw,loc,centers,work,scores,err):
    i=v["index"]
    j,d=view(arm)
    t,mass,_,_,pred,_=choice
    tag=B11 if arm=="fixed11" else B12
    first=v["first"]
    assert (pred[0,i],loc[i,0 if tag==B11 else 1].tolist())==(v["flag"],first["ix"])
    assert v["flag"]==(first["z"]>v["cut"])
    err["cut"]=max(err["cut"],abs(t[0,0]-v["cut"]))
    assert err["cut"]<2.e-4 and v["cpu_ms"]>0 and v["ms"]>0
    yes=v["flag"]
    second=v["second"]
    assert (second is not None)==(yes and arm.startswith(("full","reuse","short")))
    if tag==B12:
        assert first["work"]=={64:64,256:320,3136:3456}[work[i]]
    full=18*yes
    tile=0;extra=0
    for a,r in enumerate((first,second)):
        if r is None:
            continue
        assert r["ix"]==loc[i,j if a else int(tag==B12)].tolist()
        if a and j>=2:
            assert r["work"]==(work[i] if j==2 else 16) and r["rd"]==1
            value=scores[i,j-2]
        else:
            assert (r["work"],r["rd"]) in ((64,1),(320,2),(3456,3))
            tile+=64
            value=raw[B11 if a else tag][i+16]
        if a:
            extra=r["work"]
        err["raw"]=max(err["raw"],abs(r["raw"]-value))
        full+=r["work"]
    assert err["raw"]<3.e-6
    c=centers[d][i,j]
    if yes:
        assert v["center"]==c.tolist() and v["shape"]==shapes(c,K)
    else:
        assert v["center"] is v["shape"] is v["sha"] is None
    return dict(patches=3136,dots=8*3136*(full+tile),full_queries=full,redo=extra,
                drift=int(not np.array_equal(np.sort(loc[i,j]),np.sort(loc[i,0]))))


def main():
    run,cross=parents()[:2]
    cfg=read(run)
    job=cfg["source"]
    assert read(cross)["source"]==job and not cfg["pilot"] and cfg["arms"]==list(ARMS)
    uuid,samples=exclusive(run)
    with parent_file(cross,"by.csv").open() as f:
        prior={(r["product"],int(r["peak"]),int(r["local"])):r for r in csv.DictReader(f)
               if r["side"]=="784" and r["scope"]=="all" and r["rule"]=="inverse"}
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==cfg["checks"]==1072*len(ARMS)
    off=0
    err=defaultdict(float)
    out=[];items=[];setup=[];by=[]
    for p in P:
        expired()
        ids,raw,pair,where=data(p,job)
        rows,_,_,refs=groups(p)
        meta=read(run,p+".json")
        assert ids==meta["ids"]==[r["id"] for r in rows]
        assert meta["refs"]==[r["id"] for r in refs]
        for k,v in meta["train"].items():
            err["fit"]=max(err["fit"],abs(v-raw[k][:16]).max())
        assert err["fit"]<3.e-6
        setup.append(dict(product=p,bank_ms=meta["bank"]["seconds"]*1000,
                          fit_ms=meta["setup"]["seconds"]*1000,base=meta["base"]))
        dev=rows[16:]
        items.extend(dev)
        neg=np.array([i for i,r in enumerate(dev) if not r["label"]])
        tiny=np.array([i for i,r in enumerate(dev) if r["tiny"]])
        expected={k:derive(VIEWS[11 if k=="fixed11" else 12],raw,neg) for k in ARMS}
        loc,centers,work,scores=recover(p,run,job,ids,raw,pair,where,err)
        log=defaultdict(list)
        for phase,order,idx in cycle(dev,ARMS,p):
            for arm in order:
                for i in idx:
                    v=events[off];off+=1
                    assert (v["phase"],v["product"],v["arm"],v["index"],v["id"])==(phase,p,arm,i,dev[i]["id"])
                    count=confirm(v,arm,expected[arm],raw,loc,centers,work,scores,err)
                    log[arm,i].append((v,count))
        for i,r in enumerate(dev):
            masks={}
            if r["tiny"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                mask=y*1024+x
                assert r["label"] and len(mask)==r["mask_pixels"]
            for arm in ARMS:
                (a,counts),(b,_)=log[arm,i][-2:]
                assert a["phase"]=="forward" and b["phase"]=="reverse"
                for v,c in log[arm,i]:
                    assert counts==c and all(a[h]==v[h] for h in ("first","second","flag","cut","center","shape","sha"))
                j,d=view(arm)
                cov=0.
                if a["flag"] or r["tiny"]:
                    center=centers[d][i,j]
                    pixels=pairs(dict(side=784,center=center,style=shapes(center,K),digest=None),{},masks)
                    assert pixels.shape==(2048,) and len(np.unique(pixels))==2048
                    if a["flag"]:
                        assert a["sha"]==sha(pixels.astype(np.int32).tobytes())
                    if r["tiny"]:
                        cov=np.isin(pixels,mask,assume_unique=True).sum()/len(mask)
                out.append(dict(arm=arm,product=p,id=r["id"],positive=int(r["label"]),tiny=int(r["tiny"]),
                           alert=int(a["flag"]),called=int(a["second"] is not None),digest=a["sha"],
                           cover2048=cov,forward=a["ms"],reverse=b["ms"],cpu=(a["cpu_ms"]+b["cpu_ms"])*.5,
                           peak=max(a["peak_mib"],b["peak_mib"]),extra=max(a["above_mib"],b["above_mib"]),
                           reserved=max(a["reserved_mib"],b["reserved_mib"]),support=work[i],**counts))
        for arm in ARMS:
            r=[v for v in out if v["arm"]==arm and v["product"]==p]
            summary=report(arm,r,p)
            _,mass,_,_,flag,_=expected[arm]
            x=np.array([v["cover2048"] for v in r])[tiny]
            summary.update(m14=mass@flag[1:,tiny].mean(1),m14_half=mass@(flag[1:,tiny]&(x>=.5)).mean(1),
                           m14_cover=mass@(flag[1:,tiny]*x).mean(1))
            j,d=view(arm)
            if j<=1 and arm!="fixed11":
                prev=prior[p,j+11,d]
                assert summary["half2048"]==int(prev["half"])
                assert np.isclose(summary["m14_half"],float(prev["m14_half"]))
            by.append(summary)
        print(p,off,dict(err),flush=True)
    assert off==len(events) and len(items)==506
    summary=[]
    for arm in ARMS:
        s=report(arm,[v for v in out if v["arm"]==arm],"all")
        for key in ("m14","m14_half","m14_cover"):
            s[key]=np.mean([v[key] for v in by if v["arm"]==arm])
        summary.append(s)
    diff,scenario=paired(out,items,list(ARMS),("fixed11","fixed12","blank12","full11","full12"))
    for name,rows in dict(summary=summary,by=by,setup=setup,paired=diff,scenario=scenario,all=out).items():
        table(name+".csv",rows)
    save("summary.json",dict(source=run,quality=cross,uuid=uuid,samples=samples,check=dict(err),events=off,
                             items=len(items),arms=len(ARMS),batch=1,warm=10,repeats=2))


def report(arm,r,p):
    s=summarize(r,p,(2048,))
    positives=[v for v in r if v["alert"]]
    s.update(alerts=len(positives),drift=sum(v["drift"] for v in positives),all_drift=sum(v["drift"] for v in r),
             redo=np.mean([v["redo"] for v in r]),cpu=np.mean([v["cpu"] for v in r]))
    for k in (64,256,3136):
        s["final"+str(k)]=sum(v["support"]==k for v in positives)
    return s

if __name__=="__main__":
    main()
