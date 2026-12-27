"""DINO37e/f. Fixed alarms and locations evaluated jointly at equal return size."""
from collections import defaultdict
from dataclasses import asdict
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from reexpand.stage import Route,plan
from reexpand.dense import centers,head
from reservoir.guard import targets,ENDPOINTS,scores
from reviewpath.cpu import Review
from reviewpath.live import style
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.pairs import summarize
from subpatch.online import neighborhoods
from subpatch.fixed import BUDGET


def extract(z,r,model):
    field,s,ix,near,t,point=[z[r.name+"."+k] for k in ("field","score","ix","near","third","point")]
    n=r.side//14
    peak=select(field,n,"far32")
    np.testing.assert_array_equal(peak.positions,ix)
    np.testing.assert_array_equal(peak.score,s)
    tab=neighborhoods(n)
    np.testing.assert_array_equal(field[np.arange(len(s))[:,None,None],tab[ix]],near)
    mu=s[:16].mean()
    sd=s[:16].std()
    np.testing.assert_array_equal(point,centers((near.astype(float)-mu)/sd,ix,t,n,model))
    return s,ix,point,near,t


def measured(p,r,rows,g,raw,truth,engine,cache,saved):
    s,ix,point,near,t=raw
    n=r.side//14*SUB
    perf,flags,_,mass=summarize(s,g,rows)
    tiny=g["pos"][g["tiny"][g["pos"]]]
    sel=slice(16,len(rows))
    data=np.zeros((len(rows),2,len(BUDGET),len(ENDPOINTS)))
    for i,v in truth.items():
        j=i+16
        pts=point[j]
        for a,shape in enumerate(("circle",style(pts,n,"inverse"))):
            key=(i,n,int(pts[0]),int(pts[1]),shape)
            if key not in cache:
                cache[key]=scores(engine(pts,n,shape),v,bool(g["tiny"][j]))
            data[j,a]=cache[key]
    out=[]
    prefix=r.name+"."
    saved.update({prefix+"s":s,prefix+"ix":ix,prefix+"point":point,prefix+"quality":data[sel]})
    for a,shape in enumerate(("circle","inverse")):
        row=dict(arm=r.name+"."+shape,route=r.name,product=p,shape=shape,
            **asdict(r),work=r.depth_cost,pairs=r.attention_cost,**perf)
        for b,area in enumerate(BUDGET):
            values=data[:,a,b]
            for j,name in enumerate(ENDPOINTS):
                row[name+str(area)]=values[:len(rows)][flags[:len(rows)],j].sum()
                if name in ("hit","half","cover"):
                    row["m14_"+name+str(area)]=np.mean(mass*values[tiny,j])
                    row["pure_"+name+str(area)]=values[tiny,j].sum()
            row["capture"+str(area)]=row["cover"+str(area)]/len(tiny)
        out.append(row)
    return out


def observe(jobs,p,fit,engine):
    rows,h,g,refs=groups(p)
    ids=[r["id"] for r in rows+h]
    model=head(fit,p)
    truth=targets(rows[16:])
    cache={};by=[];saved={};seen={}
    for job in jobs:
        expired()
        cfg=read(job)
        assert cfg["fit"]==fit and not cfg["probe"]
        base=read(job,p+".json")
        assert base["ids"]==ids and base["refs"]==[r["id"] for r in refs]
        with np.load(parent_file(job,p+".npz")) as f:
            for name,settings in cfg["routes"].items():
                r=Route(**settings)
                assert name==r.name
                raw=extract(f,r,model)
                if name in seen:
                    for u,v in zip(raw,seen[name],strict=True):
                        np.testing.assert_array_equal(u,v)
                    continue
                seen[name]=raw
                by+=measured(p,r,rows,g,raw,truth,engine,cache,saved)
    np.savez_compressed(OUT/(p+".npz"),**saved)
    save(p+".json",dict(ids=ids,refs=[r["id"] for r in refs]))
    print(p,len(by),len(cache),flush=True)
    return by


def reduce(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["arm"]].append(r)
    out=[]
    for arm,items in groups.items():
        assert [r["product"] for r in items]==list(P)
        d={k:items[0][k] for k in ("arm","route","shape","side","stop","begin","end","k","rep","weight","signal","work","pairs")}
        for name in items[0]:
            if name in d or name in ("product","cut"):
                continue
            vals=np.asarray([r[name] for r in items])
            d[name]=vals.mean() if name.startswith(("m14","roc","auc","capture")) else vals.sum()
        for key in ("m14","m14_half2048","m14_cover2048","micro","fp","half2048","hit2048"):
            base=groups["s784.b12."+d["shape"]]
            diff=np.asarray([a[key]-b[key] for a,b in zip(items,base,strict=True)])
            d[key+"_delta"]=diff.mean() if key.startswith("m14") else diff.sum()
            if key in ("m14","m14_half2048","half2048"):
                d[key+"_positive"]=(diff>1.e-10).sum()
                d[key+"_worst5"]=(diff.sum()-diff.max())/(5 if key.startswith("m14") else 1)
        out.append(d)
    return out


def main():
    jobs=[]
    for job in parents():
        if read(job).get("routes") and not read(job).get("probe"):
            jobs.append(job)
    fit=read(jobs[0])["fit"]
    engine=Review()
    stats=[item for p in P for item in observe(jobs,p,fit,engine)]
    macro=reduce(stats)
    table("by.csv",stats)
    table("macro.csv",macro)
    for key in ("circle","inverse"):
        data=[r for r in macro if r["shape"]==key]
        table(key+".csv",data)
    fixed={"s784.b11.inverse":(162,17,126),"s784.b12.inverse":(148,9,111),"s588.b12.inverse":(162,19,115)}
    for k,v in fixed.items():
        row=next(r for r in macro if r["arm"]==k)
        assert tuple(row[j] for j in ("micro","fp","half2048"))==v
    dump_metrics([metric("DINO37e","six-dev",r["arm"],"m14_half",r["m14_half2048"],"ratio","macro.csv")
                  for r in macro if r["shape"]=="inverse"])
    save("summary.json",dict(sources=jobs,arms=len(macro),engine=engine.meta,fit=fit,areas=BUDGET,measures=ENDPOINTS,
        delta="vs 784 fixed B12 and same shape. Pure sums over all 213 tiny, ignoring alarm.",
        work="Sum of image tokens over blocks. Pairs includes class. Neither includes early bank cost."))


if __name__=="__main__":
    main()
