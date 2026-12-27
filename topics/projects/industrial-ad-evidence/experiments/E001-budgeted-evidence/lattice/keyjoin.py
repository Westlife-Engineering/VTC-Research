"""D59b. Paired contrasts after averaging over the complete phase cycle."""
import numpy as np
from common import parent_file,save
from contrast.score import P
from evidence.verify import groups
from lattice.keyscore import HEADS,ROWS,FIELDS
from lattice.keys import BLOCK,MODES
from accelerated.tail import bootstrap
from scorecard import read,parents,table


def slices(arr):
    out={"all":arr[:1]}
    for j,mode in enumerate(MODES):
        out[mode]=arr[1+BLOCK*j:1+BLOCK*(j+1)]
    return out


def compare(arm,hd,key,x,draw,flags):
    mu=x.mean(0)
    obs=x.sum(1)
    sample=draw@mu
    row=dict(arm=arm,head=hd,contrast=key)
    for j,name in enumerate(FIELDS):
        row[name]=mu[:,j].sum()
        if name in ("half","micro","fp","m14","m14_half","pure","cover","any_patch","tp"):
            lo,hi=np.percentile(sample[:,j],[2.5,97.5])
            row.update({name+"_lo":lo,name+"_hi":hi,name+"_min":obs[:,j].min(),name+"_max":obs[:,j].max()})
    by=[dict(arm=arm,head=hd,contrast=key,product=p,**dict(zip(FIELDS,mu[ok].sum(0),strict=True)))
          for p,ok in zip(P,flags,strict=True)]
    row["positive"]=sum(v["half"]>1.e-9 for v in by)
    row["negative"]=sum(v["half"]< -1.e-9 for v in by)
    return row,by


def main():
    jobs=parents()[:2]
    data={}
    rows=[r for p in P for r in groups(p)[0][16:]]
    flags=np.array([[r["product"]==p for r in rows] for p in P])
    u=bootstrap(rows).astype(float)
    for src in jobs:
        cfg=read(src)
        assert tuple(cfg["fields"])==FIELDS and tuple(cfg["heads"])==HEADS
        for arm in cfg["arms"]:
            batch=[]
            for p in P:
                with np.load(parent_file(src,p+".npz")) as f:
                    batch.append(f[arm])
                assert read(src,p+".json")["ids"]==[r["id"] for r in rows if r["product"]==p]
            assert arm not in data
            data[arm]=slices(np.concatenate(batch,2))
    out=[];diff=[];by=[]
    for hd,i in zip(HEADS,range(len(HEADS)),strict=True):
        anchor=data["anchor"]["all"][:,i]
        for arm,panels in data.items():
            full=panels["all"][:,i]
            for mode,values in panels.items():
                if len(values)==0:
                    continue
                row,prod=compare(arm,hd,mode,values[:,i],u,flags)
                out.append(row)
                by.extend(prod)
                if arm=="anchor":
                    continue
                for key,base in (("full",full),("anchor",anchor)):
                    row,prod=compare(arm,hd,mode+"-"+key,values[:,i]-base,u,flags)
                    diff.append(row)
                    by.extend(prod)
            if arm=="anchor":
                continue
            for key,x in (("interaction",panels["joint"]-panels["key"]-panels["query"]+panels["all"]),
                          ("joint-shift",panels["joint"]-panels["shift"]),
                          ("joint-query",panels["joint"]-panels["query"])):
                row,prod=compare(arm,hd,key,x[:,i],u,flags)
                diff.append(row)
                by.extend(prod)
        for mode in ROWS:
            v=data["compressed"][mode]-data["native"][mode]
            row,prod=compare("compressed",hd,mode+"-native",v[:,i],u,flags)
            diff.append(row)
            by.extend(prod)
    table("heads.csv",out)
    table("contrasts.csv",diff)
    table("products.csv",by)
    save("summary.json",dict(jobs=jobs,n=506,bootstrap=4096,
         note="Average whole-product phase choices for each item first. Product, label, tiny paired resamples. T16 first bank."))

if __name__=="__main__":
    main()
