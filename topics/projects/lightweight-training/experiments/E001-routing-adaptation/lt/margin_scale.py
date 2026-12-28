"""J2b. Factor mean two-image margins into magnitude and direction changes."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .locks import ROOT,digest
from .score_io import check
from .pixel_audit import save


SOURCE=ROOT/"scores/matched-train-audit-1f169b9f-dbda-4ee8-8c50-2863cab4969f"
SHA="0501c094902b015248fc41875ee3920d1b330815930f7f8b7473fac3ab7b91d2"
CELLS={("VN","vis"):149,("VI","vis"):147,("VV","type"):83,("VV","loc"):74}
DRAWS=2000
SEED=20261228


def raw():
    check(digest(SOURCE/"summary.json")==SHA,"J2 receipt")
    hashes=json.loads((SOURCE/"summary.json").read_bytes())["outputs"]
    def read(name):
        path=SOURCE/(name+".csv")
        check(digest(path)==hashes[path.name],"J2 file "+name)
        with path.open() as f:
            return list(csv.DictReader(f))
    return read("edges"),read("estimates")


def cell(rows,model,subset,field,n):
    def one(name,kind):
        data={}
        for r in rows:
            if (r["arm"],r["subset"],r["field"],r["control"])!=(model+"-"+name,subset,field,kind):
                continue
            key=tuple(r[k] for k in ("category","camera","left","right"))
            check(key not in data and key[2]!=key[3] and int(r["orders"])==(4 if kind=="common" else 2),
                  "J2 edge identity")
            data[key]=float(r["x"]),float(r["y"]),int(r["actual_four"])
        check(len(data)==n,"J2 panel size")
        return data
    a,b=[one(name,"common") for name in ("point","difference")]
    check(a.keys()==b.keys(),"J2 missing matched edge")
    if field=="vis":
        check(one("point","same_prompt")==a and one("difference","same_prompt")==b,"vis prompt drift")
    ids=sorted(a)
    data=np.asarray([[z[k] for k in ids] for z in (a,b)],dtype=float)
    check(np.isfinite(data).all() and np.isin(data[:,:,2],[0,1]).all(),"J2 invalid values")
    return data,np.asarray([k[0] for k in ids])


def draws(products,seed,count):
    names,idx=np.unique(products,return_inverse=True)
    rng=np.random.default_rng(seed)
    mult=rng.multinomial(len(names),np.full(len(names),1/len(names)),size=count)
    w=np.vstack([np.ones(len(idx)),mult[:,idx]])
    return w/w.sum(axis=1,keepdims=True)


def compare(data,w):
    x,y,ok=data.transpose(2,0,1)
    m,b=(x+y)*.5,(x-y)*.5
    r=np.hypot(m,b)
    u=np.divide(m,r,out=np.zeros_like(r),where=r>0)
    mean=lambda a:w@a.T
    delta=lambda h:h[...,1]-h[...,0]
    gap=mean(m*2)
    scale=np.sqrt(mean(r*r))
    check((scale>0).all(),"undefined rescaling of zero margins")
    z=gap/scale
    d=dict(gap=delta(gap),scale=delta(scale),normalized=delta(z),
           group_scale=delta(scale)*z.mean(-1),group_direction=delta(z)*scale.mean(-1),
           pair_scale=mean((r[1]-r[0])*(u[1]+u[0])),
           pair_direction=mean((u[1]-u[0])*(r[1]+r[0])),
           local_direction=delta(mean(u)),offset=delta(mean(abs(b))),
           weakest=delta(mean(m-abs(b))),
           direction=delta(mean((m>0)+.5*(m==0))),
           both_over_foil=delta(mean(((x>0)&(y>0)).astype(float))),
           actual_four=delta(mean(ok)))
    for tag,j in (("point",0),("difference",1)):
        d[tag+"_scale"]=scale[:,j]
        d[tag+"_gap"]=gap[:,j]
        d[tag+"_normalized"]=z[:,j]
    for tag,mask in (("positive",m[0]>0),("tied",m[0]==0),("negative",m[0]<0)):
        d["was_"+tag]=mean(2*(m[1]-m[0])*mask)
    for keys in (("group_scale","group_direction"),("pair_scale","pair_direction"),
                 ("was_positive","was_tied","was_negative")):
        check(np.max(abs(sum(d[k] for k in keys)-d["gap"]))<1.e-11,"inconsistent decomposition")
    return d


def count_moves(data):
    x,y,ok=data.transpose(2,0,1)
    m=x+y
    out={}
    for i,name in enumerate(("point","difference")):
        out[name+"_zero"]=int(((x[i]==0)&(y[i]==0)).sum())
        out[name+"_small"]=int((np.maximum(abs(x[i]),abs(y[i]))<.125).sum())
        out[name+"_tie"]=int((m[i]==0).sum())
        out[name+"_win"]=int((m[i]>0).sum())
    for name,a in (("win",m>0),("left",x>0),("right",y>0),
                   ("both",(x>0)&(y>0)),("actual",ok>0)):
        out[name+"_up"]=int((a[1]&~a[0]).sum())
        out[name+"_down"]=int((a[0]&~a[1]).sum())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows,old=raw()
    tables={"effects":[],"counts":[]}
    for j,((subset,field),n) in enumerate(CELLS.items()):
        for model in ("map","peak"):
            a,products=cell(rows,model,subset,field,n)
            w=draws(products,SEED+j,DRAWS)
            values=compare(a,w)
            header=dict(model=model,subset=subset,field=field,n=n,products=len(set(products)))
            history={r["metric"]:r for r in old if (r["arm"],r["base"],r["subset"],r["field"],r["control"])==
                     (model+"-difference",model+"-point",subset,field,"common")}
            for k in ("gap","weakest","direction","both_over_foil","actual_four"):
                check(abs(float(history[k]["mean"])-values[k][0])<1e-11,"J2 mismatch "+k)
            tables["counts"].append(dict(**header,**count_moves(a)))
            for k,dist in values.items():
                lo,hi=np.quantile(dist[1:],[.025,.975])
                tables["effects"].append(dict(**header,term=k,estimate=dist[0],lo=lo,hi=hi))
    args.out.mkdir(exist_ok=False)
    save(args.out,tables,dict(source=str(SOURCE),sha256=SHA,seed=SEED,draws=DRAWS,
                              script=digest(__file__),numpy=np.__version__,command=shlex.join(sys.argv)))
    print(args.out,digest(args.out/"summary.json"))

if __name__=="__main__":
    main()
