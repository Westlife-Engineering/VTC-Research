"""Nested leave-one-normal-out check of score symmetry. No evaluation queries or labels."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import csv
import sys
import numpy as np
from control import R,put,get,sha,digest
from refs import plan
from runio import grouped,rows
from minimal import risk


def second(d):
    return np.partition(d,-2,axis=-1)[...,-2]


def gap(d,query,selected):
    selected=np.asarray(selected)
    assert d.shape==(len(d),len(d),576)
    assert 0<=query<len(d) and query not in selected
    m=len(selected)
    assert m>=2 and len(set(selected))==m and min(selected)>=0 and max(selected)<len(d)
    a=d[query,selected,:].min(0)
    normal=d[np.ix_(selected,selected)].copy()
    normal[np.arange(m),np.arange(m)]=2
    normal=normal.min(1)
    sym=np.minimum(normal,d[selected,query,:])
    r=risk(a,second(normal));rp=risk(a,second(sym))
    assert rp>=r
    return dict(m=m,ordinary=r,symmetric=rp,delta=rp-r,changed=int(rp!=r),
                cross_half=int(r<.5<=rp),ordinary_zero=int(r==0),ordinary_one=int(r==1),
                symmetric_zero=int(rp==0),symmetric_one=int(rp==1))


def crossfit(name,d,ids,cfg):
    allrows=[]
    for q in range(len(d)):
        rest=np.delete(np.arange(len(d)),q)
        for method in cfg["methods"]:
            order=plan(d[np.ix_(rest,rest)],[ids[i] for i in rest],method,cfg["seed"])
            for cap in cfg["counts"]:
                sub=np.sort(rest[order[:cap]])
                row=gap(d,q,sub)
                allrows.append(dict(product=name,q=q,method=method,cap=cap,
                                    selected=sub.tolist(),**row))
    for method in cfg["methods"]:
        mean=np.mean([r["symmetric"] for r in allrows if r["cap"]==32 and r["method"]==method])
        assert abs(mean-.5)<1e-12
    return allrows


def aggregate(rows,by_product):
    tables=defaultdict(list)
    for row in rows:
        ds,p=row["product"].split("/")
        tables[(ds,p if by_product else "ALL",row["method"],row["cap"])].append(row)
    out=[]
    for (ds,p,method,cap),cells in sorted(tables.items()):
        record=dict(dataset=ds,product=p,method=method,cap=cap,images=len(cells),
                    min_m=min(t["m"] for t in cells),max_m=max(t["m"] for t in cells))
        for key in ("ordinary","symmetric","delta","changed","cross_half","ordinary_zero",
                    "ordinary_one","symmetric_zero","symmetric_one"):
            record[key]=sum(r[key] for r in cells)
            if key in ("ordinary","symmetric","delta"):
                record[key]/=len(cells)
        out.append(record)
    return out


def physical(b,name,options):
    from reduced import arms,SPECS
    from bank import MERGER
    out={}
    for arm in arms():
        target=b.host(arm)
        spec=SPECS[arm]
        meta=target.metadata
        m=min(len(b.ids),spec.search)
        assert meta["indices"]==sorted(options[spec.method]["order"][:spec.search])
        assert meta["distribution_indices"]==sorted(options[spec.method]["order"][:spec.risk])
        assert meta["tensor_bytes"]==m*576*3584*2+int(spec.base==MERGER)*576*2*4
        assert meta["product"]==name and meta["pinned"] is False
        assert meta["resident_bytes"]==meta["tensor_bytes"]+meta["statistic_bytes"]
        if m==len(b.ids):
            assert b.record["fields"]["merger"]["sha"]==meta["merger_sha"]
        out[arm]=meta
    return out


def main(file):
    from study import path_for
    from reduced import _Builder
    cfg=get(file)["config"]
    assert cfg["samples"]==["support"] and cfg["parents"]==["R00a1","D01"]
    out=file.parent/"out";out.mkdir()
    order=get(path_for("D01","out/orders.json"))
    raw=[]; material={}
    for name,group in grouped(rows(["support"])).items():
        bank=_Builder.open(name,pin=False)
        assert bank.ids==[r["id"] for r in group]
        material[name]=physical(bank,name,order[name]["methods"])
        raw.extend(crossfit(name,bank.pairs,bank.ids,cfg))
        del bank
        print(name,len(raw),flush=True)
    assert len(raw)==844*8 and len(material)==27
    put(out/"rows.json",raw)
    put(out/"material.json",material)
    for filename,grouped_by_product in [("products.csv",True),("summary.csv",False)]:
        table=aggregate(raw,grouped_by_product)
        with (out/filename).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(table)
    put(out/"summary.json",dict(rows=len(raw),products=len(material),
          checks=sum(len(u) for u in material.values()),hash=sha(out/"material.json"),table=table))


if __name__=="__main__":
    main(Path(sys.argv[1]))
