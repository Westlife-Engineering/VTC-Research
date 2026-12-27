"""DINO40c3. Independently reconstruct and compare the ordered pixel output for every request."""
import csv
from collections import defaultdict
from functools import lru_cache
import numpy as np
from accelerated.verify import exclusive
from common import expired,save,parent_file,read_jsonl,sha
from contrast.score import P
from dose.prefix import tangent,single,merge
from ensemblebank.field import aggregate
from evidence.verify import groups,mask_pixels
from mapfusion.audit import paired
from mapfusion.subpixel import SUB
from reservoir.distances import extension
from scale.score import alerts
from scorecard import parents,read,table,roc_weights
from smalltower.stream import cycle
from timing import stat

ARMS=("min.min","min.tile","map32.map32","map32.min")
N=56*SUB

@lru_cache(maxsize=1000)
def review(a,b):
    pts=np.array([a,b])
    y,x=np.divmod(pts,N)
    far=np.hypot(y[0]-y[1],x[0]-x[1])*1024/N>2*np.sqrt(2048/(2*np.pi))
    axis=tangent(pts,N) if far else None
    pixels=merge(single(a,N,axis),single(b,N,axis))[0][:2048].astype(np.int32)
    assert len(np.unique(pixels))==2048
    return "axis" if far else "circle",pixels

def verify(v,raw,arrays):
    j=v["index"]+16
    a,b=v["arm"].split(".")
    if b=="tile":b="min"
    x=raw["0."+a+".raw"]
    assert v["score"]==x[j] and v["cut"]==max(x[:16]) and v["flag"]==(x[j]>v["cut"])
    assert v["ix"]==raw["0."+a+".ix"][j].tolist()
    assert v["location_ix"]==raw["0."+b+".ix"][j].tolist()
    if v["flag"]:
        pair=raw["0."+b+".center"][j]
        assert v["center"]==pair.tolist()
        kind,px=review(*pair)
        assert v["style"]==kind and v["digest"]==sha(px.tobytes())
        np.testing.assert_array_equal(arrays[v["digest"]],px)
    else:
        assert v["digest"] is None and v["style"] is None and v["center"] is None
    fast=v["arm"]=="min.min"
    rounds=v["rounds"]
    assert v["approx"]==(128 if fast else 0)
    if fast and not v["recovered"]:
        assert rounds==0 and v["work"]==18 and not v["full"]
    else:
        assert v["work"]=={1:64,2:320,3:320+56**2}[rounds]+18*(int(fast)+int(v["flag"]))
        assert v["full"]==(rounds==3)

def by_product(run,p,events,offset):
    check=read(run)["job"]
    meta=read(run,p+".json")
    rows,h,g,old=groups(p)
    refs=old+extension(read(check)["pool"],p)
    dev=rows[16:]
    assert meta["ids"]==[r["id"] for r in dev]
    assert meta["train"]==[r["id"] for r in rows[:16]]
    assert meta["refs"]==[r["id"] for r in refs]
    with np.load(parent_file(check,p+".npz")) as f:raw=dict(f)
    assert raw["ids"].tolist()==meta["train"]+meta["ids"] and raw["refs"].tolist()==meta["refs"]
    with np.load(parent_file(run,p+".outputs.npz")) as f:
        arrays=dict(zip(f["digests"].tolist(),f["pixels"],strict=True))
    for k,v in meta["setup"].items():np.testing.assert_array_equal(v,raw["0."+k+".raw"][:16])
    index=defaultdict(dict)
    for phase,order,indices in cycle(dev,ARMS,p):
        for arm in order:
            for i in indices:
                expired()
                v=events[offset];offset+=1
                assert (p,phase,arm,i,dev[i]["id"])==(v["product"],v["phase"],v["arm"],v["index"],v["id"])
                assert np.isfinite(v["ms"]) and min(v["ms"],v["cpu_ms"])>0
                verify(v,raw,arrays)
                index[arm,i][phase]=v
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    masks={}
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks[i]=y*1024+x
    details=[];quality=[]
    for k in (0,1,2):
        for arm in ("min.min","min.map32","map32.map32","map32.min"):
            a,b=arm.split(".")
            x=raw[f"{k}.{a}.raw"]
            loc=raw[f"{k}.{b}.center"]
            alarm=x>max(x[:16])
            m=alerts(x[tiny,None]>x[neg],14)
            c=[]
            for i in tiny:
                pixels=review(*loc[i])[1]
                c.append(np.isin(pixels,masks[i],assume_unique=True).sum()/len(masks[i]))
            c=np.array(c)
            ok=alarm[tiny]
            quality.append(dict(draw=k,arm=arm,product=p,n=len(dev),ntiny=len(tiny),
                fp=alarm[neg].sum(),micro=ok.sum(),tp=alarm[pos].sum(),joint=(ok&(c>0)).sum(),
                half=(ok&(c>=.5)).sum(),capture=(c*ok).mean(),macro_geo=c.mean(),m14=m.mean(),
                m14_half=(m*(c>=.5)).mean(),m14_cover=(m*c).mean(),roc05=roc_weights(x,neg)[tiny].mean()))
    for arm in ARMS:
        for i,r in enumerate(dev):
            visits=index[arm,i]
            f=visits["forward"]
            for other in visits.values():
                assert all(f[key]==other[key] for key in ("id","flag","digest","score","center","work","ix","location_ix","full"))
            z=0.
            if f["flag"] and i+16 in masks:
                mask=masks[i+16]
                z=np.isin(arrays[f["digest"]],mask,assume_unique=True).sum()/len(mask)
            details.append(dict(product=p,arm=arm,id=r["id"],forward=f["ms"],reverse=visits["reverse"]["ms"],
                        alert=f["flag"],positive=r["label"],tiny=i+16 in masks,called=False,cover2048=z,
                        work=f["work"],approx=f["approx"],recover=f["recovered"],full=f["full"],axis=f["style"]=="axis",
                        peak=max(v["peak_mib"] for v in visits.values()),above=max(v["above_mib"] for v in visits.values())))
    return details,quality,offset,dev

def times(items,p):
    out=[]
    for arm in ARMS:
        a=[d for d in items if d["arm"]==arm and (p=="all" or d["product"]==p)]
        v=np.array([[r["forward"],r["reverse"]] for r in a])
        alert=np.array([r["alert"] for r in a])
        fp=np.array([not r["positive"] for r in a])&alert
        tiny=np.array([r["tiny"] for r in a])&alert
        z=np.array([r["cover2048"] for r in a])
        out.append(dict(product=p,arm=arm,**stat(v.ravel()),items=len(a),forward=v[:,0].mean(),reverse=v[:,1].mean(),
              flagged_ms=v[alert].mean(),negative_ms=v[~alert].mean(),alerts=alert.sum(),fp=fp.sum(),micro=tiny.sum(),
              joint=(z>0).sum(),half=(z>=.5).sum(),axis=sum(d["axis"] for d in a),
              fp32=np.mean([d["work"] for d in a]),fp16=np.mean([d["approx"] for d in a]),
              recovered=sum(d["recover"] for d in a),full=sum(d["full"] for d in a),
              peak=max(d["peak"] for d in a),above=max(d["above"] for d in a)))
    return out

def main():
    run=parents()[0]
    cfg=read(run)
    uuid,samples=exclusive(run)
    assert cfg["batch"]==1 and cfg["warm"]==10 and cfg["arms"]==list(ARMS)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==cfg["events"]==1072*len(ARMS)
    off=0;details=[];quality=[];allrows=[]
    for p in P:
        d,q,off,rows=by_product(run,p,events,off)
        details+=d;quality+=q;allrows+=rows
        print(p,off,flush=True)
    assert off==len(events)
    total=aggregate(quality,("draw","arm"))
    old=parents()[1]
    with parent_file(old,"all.csv").open() as f:
        src=[r for r in csv.DictReader(f) if r["arm"]=="s784.inverse"]
    current=[v for v in events if v["arm"]=="min.min" and v["phase"]=="forward"]
    assert len(src)==len(current)==506
    for before,now in zip(src,current,strict=True):
        assert (before["id"],int(before["alert"]),int(before["full_queries"]))==(now["id"],int(now["flag"]),now["work"])
        assert now["ix"]==[int(before["first"]),int(before["second"])]
        if now["flag"]:assert now["center"]==[int(before["c1"]),int(before["c2"])]
    with parent_file(old,"macro.csv").open() as f:
        base=next(r for r in csv.DictReader(f) if r["arm"]=="s784.inverse")
    for k in ("m14","roc05","tp","fp","micro","m14_half","m14_cover","joint","half"):
        col=k+"2048" if k in ("m14_half","m14_cover","joint","half") else k
        assert abs(total[0][k]-float(base[col]))<1.e-12
    durations=[r for p in ("all",*P) for r in times(details,p)]
    for row in durations[:len(ARMS)]:
        arm=row["arm"] if row["arm"]!="min.tile" else "min.min"
        ref=next(q for q in total if q["draw"]==0 and q["arm"]==arm)
        for key in ("fp","micro","joint","half"):assert row[key]==ref[key]
    pairs,scenarios=paired(details,allrows,ARMS,refs=ARMS)
    for fname,rows in (("quality",total),("by",quality),("measured",durations),("pairs",pairs),("scenarios",scenarios),("details",details)):
        table(fname+".csv",rows)
    save("summary.json",dict(source=run,uuid=uuid,samples=samples,events=off,arms=ARMS,positives=sum(e["flag"] for e in events),
        lists=review.cache_info().misses,checks="dense scores, flags, both pairs, coordinates, list, replay work, timing, draw=0 counts"))
if __name__=="__main__":main()
