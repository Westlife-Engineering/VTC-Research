"""DINO47a. Evaluate the full factorial for every route with a matching B11 read."""
import csv
from dataclasses import asdict
from collections import defaultdict
import numpy as np
from common import expired, parent_file, save
from contrast.score import P
from reexpand.folds import design
from reexpand.robust import block, fixed_metrics, reduce, chances
from reexpand.sensitivity import avg, FIX, load
from reexpand.stage import Route
from scorecard import parents, read, table, metric, dump_metrics


def pairs():
    yield "native", Route(784,11), Route(784,12)
    for k in (98,196,392):
        for rep in ("mean","phase"):
            for end in (11,12):
                key=f"{rep}{k}."+("open" if end==11 else "late")
                yield key,Route(784,11,3,11,k,rep),Route(784,12,3,end,k,rep)


def heads():
    return (("11","11"),("12","12"),("12","11"),("11","12"),("avg","11"),("avg","12"))


def name(tag,s,q,x,y):
    if s==q:
        return (x if s=="11" else y).name
    return tag+"."+s+"to"+q


def centered(a):
    assert np.isfinite(a).all() and a[:16].std()>1.e-8
    return (a-a[:16].mean())/a[:16].std()


def panel(file):
    raw={r.name:tuple(file[r.name+"."+k] for k in ("s","q","circle")) for r in design()}
    for key,x,y in pairs():
        lo,hi=raw[x.name],raw[y.name]
        both=.5*(centered(lo[0])+centered(hi[0]))
        for s,q in heads():
            if s!=q:
                loc=lo if q=="11" else hi
                raw[name(key,s,q,x,y)]=({"11":lo[0],"12":hi[0],"avg":both}[s],*loc[1:])
    assert len(raw)==79
    return raw


def recipe():
    jobs={r.name:r for r in design()}
    pairs_written=[]
    for key,x,y in pairs():
        assert x.name in jobs and y.name in jobs
        for s,q in heads():
            arm=name(key,s,q,x,y)
            r=x if s==q=="11" else y
            jobs[arm]=r
            pairs_written.append(dict(route=key,score=s,location=q,arm=arm,
                                   positions=r.depth_cost,pairs=r.attention_cost))
    return jobs,pairs_written


def measured(source,fold,p,jobs):
    inp=read(source)["job"]
    rows,h,g,meta=block(inp,p)
    assert meta==read(source,p+".json")
    cut=len(rows)
    with np.load(parent_file(source,p+".npz")) as f:
        z=panel(f)
    assert list(jobs)==list(z)
    out=[]
    for arm,(a,q,c) in z.items():
        row=fixed_metrics(rows,h,g,q,a)
        row["T_circle_half"]=c[:,1,1]@(a[16:cut]>a[:16].max())
        row["R30_circle_half"]=c[:,1,1]@chances(a[16:cut],a[-56:],30,2)
        job=jobs[arm]
        out.append(dict(arm=arm,product=p,fold=fold,positions=job.depth_cost,pairs=job.attention_cost,**row))
    return out,meta


def verify(out,rows,by):
    keyed={(z["arm"],z["fold"],z["product"] if by else None):z for z in out}
    n=0
    for row in rows:
        r=keyed[(row["arm"],int(row["fold"]),row["product"] if by else None)]
        fields=[s for s in row if s not in ("arm","product")]
        np.testing.assert_allclose([float(r[s]) for s in fields],[float(row[s]) for s in fields],atol=1.e-12,rtol=0)
        n+=1
    return n


def main():
    sources=parents()[:8]
    jobs,refs=recipe()
    assert len(jobs)==79
    assert len(refs)==13*6
    pools=defaultdict(list)
    by,grouped=[],[]
    checked=0
    for fold,source in enumerate(sources):
        info=read(source)
        assert fold==info["fold"] and {k.name:asdict(k) for k in design()}==info["routes"]
        sub=[]
        for p in P:
            expired()
            a,m=measured(source,fold,p,jobs)
            pools[p].append((set(m["refs"]),set(m["rest"])))
            sub.extend(a)
        macro=reduce(sub)
        for level,basename in ((sub,"by.csv"),(macro,"macro.csv")):
            with parent_file(source,basename).open() as f:
                checked+=verify(level,csv.DictReader(f),basename=="by.csv")
        by+=sub
        grouped+=macro
        print(fold,len(sub),checked,flush=True)
    assert checked==27*7*8
    for p,ls in pools.items():
        all_ids=set().union(*(a for a,b in ls))
        assert len(all_ids)==64 and all(len(a)==8 and b==all_ids-a for a,b in ls)
    with parent_file(parents()[8],"fixed-folds.csv").open() as f:
        assert verify(grouped,csv.DictReader(f),False)==27*8
    fields=[k for k in grouped[0] if k not in ("fold","arm")]
    stats=avg(grouped,fields,extremes=("R30_half2048","R30_fp"))
    table("matrix.csv",refs)
    table("by.csv",by)
    table("macro.csv",grouped)
    table("scores.csv",stats)
    table("products.csv",avg(by,FIX+("R30_circle_half",),("arm","product")))
    dump_metrics([metric("DINO47a",v["scope"],v["arm"],"R30_half",v["R30_half2048"],"items","scores.csv")
                  for v in stats])
    save("summary.json",dict(inputs=parents(),arms=len(jobs),checked=checked,d43d_fixed=27*8,
              note="Thirteen compatible pairs, T16 population mean and standard deviation per score and product/fold."))


if __name__=="__main__":
    main()
