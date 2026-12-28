"""A11b. Product-paired, exploratory budget interactions after the A11 fixed comparisons."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import recipe_deployment as rd
from .fit_choice import ci, save, DRAWS, SEED
from .fit_plot import table
from .locks import ROOT, digest
from .records import read, new
from .score import bootstrap
from .score_io import check

A11=ROOT/"scores/a11-20261228T090106Z-69d4e523-28a1-45fb-8af6-5fc6065cfa6a"
A11_SHA="fac07582e2a4ddfd5e01be0c1988accbc2584518b8a02037604ee23ea280ef83"
METRICS=(("singles","visible"),("joint_strict","visible"),("vis_alarm","visible"),
         ("vis_alarm","normal"),("vis_alarm","invisible"),("ce","all"))


def contrasts(values):
    """One value per object. Positive in gap means a bigger wide advantage at 16."""
    def take(m,k,r):
        return values[m,k,r]
    def delta(m,k):
        return take(m,k,"wide")-take(m,k,"div")
    for mode in rd.FIXED:
        for route in ("wide","div"):
            yield mode,route,take(mode,64,route),take(mode,16,route)
        yield mode,"gap",delta(mode,64),delta(mode,16)
        if mode!="base":
            yield mode,"change",delta(mode,64)-delta("base",64),delta(mode,16)-delta("base",16)


def analyze(panels,obs,draws=DRAWS):
    rows=panels["dev1"]+panels["dev2"]
    split=np.array(["dev1"]*len(panels["dev1"])+["dev2"]*len(panels["dev2"]))
    status=np.array([r["visibility"] for r in rows])
    products=np.array([r["category"] for r in rows])
    out=[]
    for panel in ("pooled","dev1","dev2"):
        for field,subset in METRICS:
            ids=np.flatnonzero(((panel=="pooled")|(split==panel))&((subset=="all")|(status==subset)))
            groups=products[ids]
            for arch in rd.NETS:
                x={(m,k,r):np.asarray([seq[i][field] for i in ids],float)
                   for (a,m,t,k,r),seq in obs.items() if a==arch and t==384}
                check(len(x)==len(rd.FIXED)*4 and all(np.isfinite(v).all() for v in x.values()),
                      "A11b paired cells")
                if field!="ce":
                    check(all(np.isin(v,[0,1]).all() for v in x.values()),"binary")
                items=list(contrasts(x))
                paired=np.column_stack([right-left for m,e,left,right in items])
                w=bootstrap(paired,groups,draws,SEED)
                for (mode,effect,left,right),samples in zip(items,w.T,strict=True):
                    d=right-left
                    binary=field!="ce" and effect in ("wide","div")
                    lo,hi=ci(samples)
                    out.append(dict(panel=panel,arch=arch,mode=mode,metric=field,subset=subset,
                        effect=effect,n=len(ids),products=len(set(groups)),draws=draws,
                        k64=float(left.mean()),k16=float(right.mean()),delta=float(d.mean()),lo=lo,hi=hi,
                        up=int((d>0).sum()) if binary else None,down=int((d<0).sum()) if binary else None))
    return out


def crosscheck(data,old):
    before={(r["panel"],r["arch"],r["policy"],r["metric"],r["subset"],r["effect"],int(r["k"])):
            float(r["delta"]) for r in old if not r["reference"]}
    for r in data:
        if r["effect"] in ("gap","change"):
            for k in (16,64):
                want=before[r["panel"],r["arch"],r["mode"],r["metric"],r["subset"],r["effect"],k]
                check(abs(want-r["k"+str(k)])<1e-10,"A11 mismatch")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    d=p.parse_args().out
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists(),"fresh output")
    check(digest(A11/"summary.json")==A11_SHA,"A11 receipt")
    log=read(A11/"summary.json")
    cmd=log["command"]
    plan=rd.prepare(rate=Path(cmd[cmd.index("--rate")+1]),schedule=Path(cmd[cmd.index("--schedule")+1]))
    panels,obs,endpoints,meta=rd.collect(*plan)
    for k in ("trace","configuration","files","runs","choices","preregistration"):
        check(json.loads(json.dumps(meta[k]))==log[k],"A11 provenance "+k)
    data=analyze(panels,obs)
    crosscheck(data,table(A11,"effects"))
    d.mkdir()
    save(d,"endpoints",endpoints)
    check(digest(d/"endpoints.csv")==log["outputs"]["endpoints.csv"],"endpoint replay")
    save(d,"effects",data)
    new(d/"summary.json",dict(a11=str(A11),a11_sha256=A11_SHA,command=sys.argv,
        source=digest(Path(__file__)),modules=log["source"],draws=DRAWS,seed=SEED,
        execution="CPU reuse only",numpy=np.__version__,python=sys.version,
        outputs={f.name:digest(f) for f in d.iterdir()}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
