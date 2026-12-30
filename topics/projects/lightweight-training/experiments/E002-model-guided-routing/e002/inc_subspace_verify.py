"""B8 second pass. Reconstruct all inputs from M7 and check post-normalization energy.

The selected-mask comparison holds V's indices on both sides offline only.
The N answer still used the 12 cells chosen from N and its own one-shot reference.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_subspace as worker,inc_subspace_design as pre,inc_subspace_op as op
from .cohort import Sample
from .config import digest
from .inc_account import table
from .inc_fuse import cohort,read,require
from .inc_mlp_check import target
from .inc_stats import bootstrap,weighted
from .runlog import tensor_digest,write_json


def measure(x,y,rx,ry,ref,touched,intersect):
    """Squared norms after projection, relative to original V−N regardless of output."""
    q=op.basis(ref)[1]
    d=x.double()-y.double()
    after=rx.double()-ry.double()
    den=d.square().sum(1)
    valid=touched&(den>0)
    record=dict(touched=int(touched.sum()),shared=int((touched&intersect).sum()),
                ignored=int((touched&~valid).sum()),used=int(valid.sum()))
    a=(d@q).square().sum(1)
    b=(after@q).square().sum(1)
    for key,num in (("pre",a),("post",b),("removed",a-b),("total",after.square().sum(1))):
        record[key]=float((num[valid]/den[valid]).mean()) if valid.any() else None
    return record


def contrast(rows,products):
    w=bootstrap(len(products),pre.DRAWS,pre.SEED)
    g=np.array([products.index(z["product"]) for z in rows])
    for label in ("all","QS","other","tiny","larger"):
        ii=np.array([label=="all" or z["bin"]==label or z["code"]==label
                     or (label=="other" and z["code"]!="QS") for z in rows])
        used=np.array([z["used"]>0 for z in rows])
        summary=dict(subset=label,pairs=int(ii.sum()),eligible=int((ii&used).sum()),
                     products=len(set(g[ii&used])),
                     no_touch=sum(t and not z["touched"] for t,z in zip(ii.tolist(),rows)),
                     **{k:sum(z[k] for z,t in zip(rows,ii) if t) for k in ("used","touched","ignored","shared")})
        for key in ("pre","post","removed","total"):
            sample=weighted(np.array([z[key] for z in rows],float)[ii],g[ii],w)
            values=sample[1:][np.isfinite(sample[1:])]
            if len(values):
                lo,hi=np.quantile(values,[.025,.975])
                yield dict(**summary,metric=key,value=sample[0],lo=lo,hi=hi,draws=len(values))
            else:
                yield dict(**summary,metric=key,value=None,lo=None,hi=None,draws=0)


def validate_gate(folder,info):
    def rows(name):
        with (folder/(name+".csv")).open() as f:
            return list(csv.DictReader(f))
    summary=rows("main")
    dose=rows("dose")
    for m in pre.MODELS:
        votes=[]
        for s in pre.SUPPORTS:
            v=[r for r in summary if r["model"]==m and r["support"]==s and
               r["subset"]=="all" and r["metric"] in pre.CONTRASTS]
            d,=[r for r in dose if r["model"]==m and r["support"]==s and r["arm"]=="joint"]
            require(len(v)==2 and all(int(r["n"])==360 and int(r["draws"])==4000 for r in v)
                    and int(d["n"])==8640,"gate denominator")
            risk=all(float(r["value"])>=.10 and float(r["lo"])>0 for r in v)
            ok=int(d["nondegenerate"])>=8208 and int(d["matched"])>=8554
            votes.append((risk,ok))
        require(info["gate"][m]==(not all(r for r,_ in votes) and all(o for _,o in votes)),"gate drift")


def rebuild(root,out):
    require(__debug__ and out==root/"summary/subspace-proof" and not out.exists(),"fresh path")
    torch.set_num_threads(1)
    inputs={}
    folder=root/"summary/subspace-design"
    index,audit=worker.index(root)
    inputs[str(folder/"audit.json")]=digest(folder/"audit.json")
    for name,h in audit["sha"].items():
        inputs[str(folder/name)]=digest(folder/name)
        require(inputs[str(folder/name)]==h,name)
    validate_gate(folder,audit)
    sample=Sample(root/"dataset")
    pairs,_,manifest=cohort(sample.data,inputs)
    original,supports,info=pre.parents(root,pairs,inputs)
    require(original.keys()==index.keys() and manifest==audit["manifest"],"M7 source mismatch")
    products=sorted({p["product"] for p in pairs.values()})
    require(len(products)==18,"products")
    lines=defaultdict(list)
    count=0
    with (folder/"rows.bin").open("rb") as stream:
        for pid,p in sorted(pairs.items()):
            hit=torch.from_numpy(target(sample,p,inputs).any(1))
            product,camera=p["product"],p["camera"]
            donor=products[(products.index(product)+1)%18]
            for m in pre.MODELS:
                names=[p[t]["view_id"] for t in ("visible","normal")]
                z=[pre.query(root,original[m,"R1",v],sample.items[v],inputs) for v in names]
                pooled=[pre.signals.pool_reference(x,(24,24),4,4)[0] for x in z]
                for s in pre.SUPPORTS:
                    q=supports[m,s,product,camera]
                    f=supports[m,s,donor,camera]
                    records=[]
                    for v,x,self_pool in zip(names,z,pooled,strict=True):
                        rec=index[m,s,v]
                        require(all(rec[k]==u for k,u in original[m,s,v].items()) and
                                rec["foreign_ref"]==info[m,s,donor,camera][0] and
                                rec["foreign_sha"]==tensor_digest(f) and
                                rec["self_sha"]==tensor_digest(self_pool),"source identity")
                        ref,rows=pre.read_rows(root,stream,rec)
                        require(torch.equal(q,ref),"reference identity")
                        expected,_=op.project(x[rec["query_cells"]],q,self_pool,f)
                        require(all(torch.equal(rows[a],expected[a]) for a in pre.ARMS),"arm replay")
                        records.append(rec)
                        count+=1
                    vi,ni=[t["query_cells"] for t in records]
                    vx,nx=[x[vi] for x in z]
                    vr,nr=[op.project(t,q)[0]["r"] for t in (vx,nx)]
                    require(tensor_digest(vr)==records[0]["arms"]["r"],"primary depends on other inputs")
                    shared=torch.tensor([i in ni for i in vi])
                    stats=measure(vx,nx,vr,nr,q,hit[vi],shared)
                    lines[m,s].append(dict(model=m,support=s,pair_id=pid,product=product,camera=camera,
                                           code=p["code"],bin=p["bin"],**stats))
    require(count==2880 and len(lines)==4 and all(len(z)==360 for z in lines.values()),"missing values")
    main=[dict(model=m,support=s,**row) for (m,s),vals in lines.items() for row in contrast(vals,products)]
    out.mkdir()
    table(out/"cases.csv",[z for group in lines.values() for z in group])
    table(out/"main.csv",main)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=manifest,inputs=inputs,
        modules={m.__name__:digest(m.__file__) for m in (op,pre,worker,sys.modules[__name__])},
        sha={p.name:digest(p) for p in out.glob("*.csv")},packets=count,gate=audit["gate"],
        scope="V consensus positions intersected with any touched patch. Project both inputs at V cells. "
              "Pre and post relative to initial squared V-N, no clipping. This is never fed to inference."))
    print(out,count,audit["gate"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    rebuild(a.root.resolve(),a.out.resolve())
