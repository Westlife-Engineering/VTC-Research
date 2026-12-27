"""D41 descriptive aggregation. Supports share workpieces and are never treated as replicates."""
import csv
import numpy as np
from common import save,parent_file
from scorecard import parents,read,table


def collect(jobs,name):
    src=[]
    for job in jobs:
        with parent_file(job,name+".csv").open() as f:
            src.extend(list(csv.DictReader(f)))
    return src


def scan(src,key,fields):
    out=[]
    for row in src:
        if row["block"]!="8x0":
            continue
        tag={k:row[k] for k in key}
        pool=[r for r in src if r["block"].startswith("8x") and all(r[k]==v for k,v in tag.items())]
        assert len(pool)==8 and pool[0]==row
        for field in fields:
            x=np.array([float(r[field]) for r in pool])
            out.append(dict(**tag,measure=field,original=x[0],mean=x.mean(),other7=x[1:].mean(),
                          minimum=x.min(),maximum=x.max(),positive=(x>1.e-8).sum(),negative=(x<-1.e-8).sum(),
                          low=pool[x.argmin()]["block"],high=pool[x.argmax()]["block"]))
    return out


def main():
    jobs=parents()[:2]
    assert read(jobs[0])["source"]==read(jobs[1])["source"]
    out=[]
    for name,keys,fields in (
        ("summary",["arm"],"half micro fp calls paid ends_hit ends_half two_hit half512 macro_half visible hidden"),
        ("paired",["arm","ref"],"avg geo one macro"),
        ("matched",["arm"],"gain obs macro ends_adv min5")):
        src=collect(jobs,name)
        kept=[]
        for r in src:
            if r["rule"] not in ("T","R30") and r["block"]!="8x0":
                continue
            if name=="paired" and r["arm"] not in ("union11","display11","full11","far11","cache11"):
                continue
            kept.append(r)
        table(name+".csv",kept)
        for row in scan(src,["rule",*keys],fields.split()):
            if row["rule"] in ("T","R30","R30c"):
                out.append(dict(source=name,**row))
    table("ranges.csv",out)
    for name in ("by","matched_by","parts"):
        rows=collect(jobs,name)
        if name!="parts":
            rows=[r for r in rows if r["block"]=="8x0" and r["rule"] in ("T","R30")]
        table(name+".csv",rows)
    save("summary.json",dict(source=jobs,rows=len(out),note="Simple descriptive ranges over eight disjoint choices of reference images."))

if __name__=="__main__":
    main()
