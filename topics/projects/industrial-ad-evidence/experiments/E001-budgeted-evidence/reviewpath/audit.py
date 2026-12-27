"""DINO34b. Replay event order and dynamic decisions. Independently rebuild every returned pixel list."""
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,sha
from contrast.score import P
from dose.prefix import merge,single,tangent
from dose.regions import components,split,caps
from evidence.verify import groups,mask_pixels
from mapfusion.area import pixel_set
from mapfusion.subpixel import SUB
from reservoir.audit_live import check_work,records,logentry,results
from reservoir.audit_adaptive import account
from reservoir.distances import extension
from reservoir.live import sources
from reviewpath.live import truths,variants,verify
from scorecard import parents,read,table
from smalltower.pairs import summarize
from subpatch.fixed import BUDGET


def lookup(reports,block):
    source={}
    for run in reports:
        side=read(run)["last"]
        with parent_file(run,"by.csv").open() as f:
            for r in csv.DictReader(f):
                if r["block"]!=block:
                    continue
                key=side,r["product"],r["mode"],r["shape"],int(r["budget"])
                assert key not in source
                source[key]=r
    return source


def reconstruct(p,run):
    keys=read(run,p+".outputs.json")["digests"]
    actual=np.load(parent_file(run,p+".outputs.npy"))
    assert actual.shape==(len(keys),2048) and actual.dtype==np.int32 and keys==sorted(set(keys))
    assert all(sha(a.tobytes())==k and np.min(a)>=0 and np.max(a)<1024**2 and np.unique(a).size==2048
               for a,k in zip(actual,keys,strict=True))
    return dict(zip(keys,actual,strict=True))


def pairs(v,output,cache):
    n=v["side"]//14*SUB
    pts=tuple(v["center"])
    shape=v["style"] or "circle"
    key=(n,pts,shape)
    if key not in cache:
        if shape=="axis":
            t=tangent(pts,n)
            ids=merge(single(pts[0],n,t),single(pts[1],n,t))[0][:2048]
        else:
            ids=pixel_set(pts,n,2048)
        cache[key]=ids
    expected=cache[key]
    if v["digest"]:
        np.testing.assert_array_equal(output[v["digest"]],expected)
    return expected


def outcomes(ids,label,r):
    mask,ends,splitset=label
    def ratio(m):
        return np.isin(ids,m,assume_unique=True).cumsum()[np.asarray(BUDGET)-1]/len(m)
    def double(parts):
        return np.minimum(ratio(parts[0]),ratio(parts[1])) if parts else np.zeros(2)
    return np.stack((ratio(mask),double(ends),double(splitset)),axis=-1)


def check(p,opts,oracle,dev,rows,g,records_p,expected,ratios,area):
    stats={}
    for k,(side,size,op,high,shape) in opts.items():
        if side==280:
            high=784
        key="first" if side==280 else "fixed" if side else op
        kind="circle" if shape=="center" else shape
        s=oracle[high]["x" if side==280 else "y" if side else "s"]
        summary,flags,_,_=summarize(s,g,rows)
        observed=np.array([records_p[k,i][-1]["flag"] for i in range(len(dev))])
        np.testing.assert_array_equal(flags[16:len(rows)],observed)
        t=np.array([r["tiny"] and r["label"] for r in dev],bool)
        calls=sum(records_p[k,i][-1]["called"] for i in range(len(dev)))
        a=np.zeros((len(dev),2,3))
        for i in range(len(dev)):
            if (k,i) in ratios:
                a[i]=ratios[k,i]
        for j,bgt in enumerate(BUDGET):
            prev=expected[high,p,key,kind,bgt]
            assert summary["micro"]==int(prev["micro"]) and summary["fp"]==int(prev["fp"]) and calls==int(prev["calls"])
            main,ends,two=a[:,j].T
            keep=t&(main>=.5)
            row=dict(arm=k,product=p,budget=bgt,mode=key,shape=shape,micro=summary["micro"],fp=summary["fp"],
                     materialized=int(shape!="center"),alerts=observed.sum(),calls=calls,axis=sum(
                     records_p[k,i][-1]["style"]=="axis" for i in range(len(dev))))
            for name,x in dict(half=keep.sum(),hit=(main[t]>0).sum(),all_half=(main>=.5).sum(),
                     cover=main[t].sum(),ends_hit=(ends>0).sum(),ends_half=(ends>=.5).sum(),
                     two_hit=(two>0).sum(),two_half=(two>=.5).sum()).items():
                assert np.isclose(float(prev[name]),x),(p,k,bgt,name,x,prev[name])
                row[name]=x
            summary["joint"+str(bgt)]=row["hit"]
            summary["half"+str(bgt)]=row["half"]
            summary["capture"+str(bgt)]=main[t].mean()
            for field in ("m14_hit","m14_half","m14_cover"):
                summary[field+str(bgt)]=float(prev[field])
            area.append(row)
        stats[k]=summary
    return stats


def main():
    run=parents()[0]
    uuid,nobs=exclusive(run)
    info=read(run)
    size=info["size"]
    opts=variants(size)
    keys=tuple(opts)
    assert not info["probe"] and list(keys)==info["keys"] and info["warm"]==10 and info["batch"]==1
    assert {k:list(v) for k,v in opts.items()}==info["options"]
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==len(opts)*1072
    index=sources(info["source"])
    jobs={int(s):r for s,r in info["jobs"].items()}
    expected=lookup(info["reports"],str(size)+"x0")
    off=0
    hardware=[];items=[];logs=[];area=[];measures={}
    for p in P:
        expired()
        rows,h,g,old=groups(p)
        refs=old+extension(info["pool"],p)
        meta=read(run,p+".json")
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        dev=rows[16:]
        assert meta["ids"]==ids[16:len(rows)] and meta["refs"]==refids[:size] and meta["train"]==ids[:16]
        baseline,oracle=truths(index,jobs,p,ids,refids,size)
        for s in (280,588,784):
            np.testing.assert_array_equal(meta["setup"][f"{s}.{size}"],baseline[s,size][0][:16])
        for tag,s in (("other",588),("combined",784)):
            np.testing.assert_array_equal(meta["setup"][f"{tag}.{size}"],oracle[s]["s"][:16])
        out=reconstruct(p,run)
        def audit(k,v,i):
            setting=opts[k]
            side,sz,mode,high,shape=setting
            verify(v,setting,i,baseline,oracle)
            if side:
                return check_work(v,setting[:3])
            return account(v,high,size)
        off,data=records(events,off,dev,keys,p,audit)
        cache={};seen=set();ratios={}
        for i,r in enumerate(dev):
            expired()
            if r["label"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                mask=y*1024+x
                limit=max(16,(len(mask)+19)//20)
                parts=split(mask,components(mask,2)[0],limit)
                ends=caps(parts[0],limit).get("ends",[]) if len(parts)==1 else []
                label=mask,ends,parts[:2] if len(parts)>=2 else []
            scores={}
            for k in keys:
                v=data[k,i][-1]
                z=None
                if v["flag"]:
                    pixels=pairs(v,out,cache)
                    if v["digest"]:
                        seen.add(v["digest"])
                    if r["label"]:
                        k0=v["side"],*v["center"],v["style"] or "circle"
                        if k0 not in scores:
                            scores[k0]=outcomes(pixels,label,r)
                        ratios[k,i]=scores[k0]
                        z=scores[k0][:,0]
                rec=logentry(p,r,k,data[k,i],z)
                rec.update(axis=int(v["style"]=="axis"),pixels=2048*int(bool(v["digest"])))
                logs.append(rec)
        assert seen==set(out)
        measures[p]=check(p,opts,oracle,dev,rows,g,data,expected,ratios,area)
        items+=dev
        hardware.append(dict(product=p,unique_lists=len(out),reconstructed=len(cache),
              resident_mib=meta["resident_mib"],fit_ms=1000*meta["fit"]["seconds"],
              build_ms=1000*meta["build"]["seconds"],**{"pack_"+k:t for k,t in meta["packs"].items()}))
        print(p,off,len(out),flush=True)
    assert off==len(events)
    total=[]
    for k in keys:
        for bgt in BUDGET:
            rows=[r for r in area if r["arm"]==k and r["budget"]==bgt]
            assert [r["product"] for r in rows]==list(P)
            d=dict(arm=k,budget=bgt,mode=rows[0]["mode"],shape=rows[0]["shape"],materialized=rows[0]["materialized"])
            for j in rows[0]:
                if j not in d and j!="product":
                    d[j]=sum(r[j] for r in rows)
            total.append(d)
    table("area.csv",total);table("area_by.csv",area)
    refs=("s588.inverse","s784.inverse","d588.mix.inverse","d784.mix.inverse",
          "d784.guardWide.inverse","d784.farWide.inverse")
    results("DINO34b",run,info,uuid,nobs,items,logs,hardware,measures,refs,
            delivery="Center arms stop at centers. Circle and inverse arms return 2048 ordered pixel indices per alert. Excludes human review. Shared process peak.")


if __name__=="__main__":
    main()
