"""NL02. Direction, center contraction, extent and coordinate shift audit."""
from ast import literal_eval
import csv
from itertools import combinations
from math import hypot,sqrt
from pathlib import Path
import runpy

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.grade import bootstrap
from multitask.regions import areas
from multitask.release import BOX,load,SOURCES
from pointqa.boxrules import center,area
from pointqa.read import ARMS
from pointqa.restscore import ACTIONS
from reallocateqa.multiread import locations
from reallocateqa.plan import pieces
from scorecard import dump_metrics,metric,parents,read,table

F,M,O,R=ARMS
N=14
PAIRS=[*combinations(ARMS,2),(R,O),("center",F),("center",O),("center",M),("center",R)]
DIRS={"R":(1,0),"L":(-1,0),"D":(0,1),"U":(0,-1),"DR":(1,1),"UL":(-1,-1),"DL":(-1,1),"UR":(1,-1)}


def centroid(truth):
    # Sweep exact disjoint intervals to avoid multiple weighting of overlapping labels.
    breaks=sorted({u for a,b,c,d in truth for u in (a,c)})
    mass=x=y=0.
    for left,right in zip(breaks,breaks[1:]):
        last=-1
        for low,high in sorted((b,d) for a,b,c,d in truth if a<right and c>left):
            lo=max(low,last)
            m=(right-left)*max(0,high-lo)
            mass+=m
            x+=m*(left+right)/2
            y+=m*(lo+high)/2
            last=max(last,high)
    return x/mass,y/mass,mass


def geometry(box,truth,dx=0.,dy=0.):
    if box is None:
        return (0,sqrt(2),0.,0,0,0,0)
    x,y,u,v=box
    x,u=x+dx/N,u+dx/N
    y,v=y+dy/N,v+dy/N
    cx,cy=(x+u)/2,(y+v)/2
    outside=int(not (0<=cx<1 and 0<=cy<1))
    clip=int(not (x>=0 and y>=0 and u<=1 and v<=1))
    hit=any(a<=cx<c and b<=cy<d for a,b,c,d in truth)
    gap=min(hypot(max(a-cx,cx-c,0),max(b-cy,cy-d,0)) for a,b,c,d in truth)
    best=0.
    for t in truth:
        a,b,c,d=t
        z=max(0,min(c,u)-max(a,x))*max(0,min(d,v)-max(b,y))
        best=max(best,z/(area(t)+area(box)-z))
    return (int(hit),gap,best,int(best>0),int(best>=.5),outside,clip)


def expected_shift(layout,weights):
    spans=pieces(layout,"hot")
    m=np.zeros(196)
    for ix,_ in spans:
        n=int(sqrt(len(ix)))
        assert n*n==len(ix)
        assert ix==[ix[0]+14*i+j for i in range(n) for j in range(n)]
        m[ix]=-(n-1)/2
    return float(np.dot(weights,m)/weights.sum())


def collect(rid,nh):
    h=read(rid)
    assert h["rest"]==80 and h["pilot"]==16 and h["inputs"][3]==nh
    boxes=load("mmad_bbox.json",BOX)
    hist={}
    for r in csv.DictReader(parent_file(rid,"images.csv").open()):
        hist.setdefault(r["id"],{})[r["arm"]]=r
    ref={x["id"]:x for x in read_jsonl(parent_file(nh,"multi.jsonl")) if x["id"] in hist}
    assert len(ref)==len(hist)==96
    rows=[];checks=[]
    for name,arms in hist.items():
        d=arms[F]
        b=boxes[name]
        w,h=b["width"],b["height"]
        truth=[(x/w,y/h,u/w,v/h) for x,y,u,v in b["gt_boxes"]]
        x,y,mass=centroid(truth)
        assert abs(mass-float(d["area"]))<1e-12
        design=ref[name]["design"]
        assert design==locations(ref[name]["values"])
        weights=np.asarray(areas(b,14))
        shift={F:0.,M:-.5,O:expected_shift(design["own"],weights),R:expected_shift(design["mirror"],weights)}
        record=dict(id=name,index=int(d["index"]),source=d["source"],part=d["part"],
                    area=mass,nbox=len(truth),tx=x,ty=y)
        values={}
        for a in ACTIONS:
            raw=arms[a]
            box=literal_eval(raw["box"])
            g=geometry(box,truth)
            assert all(abs(g[i]-float(raw[k]))<1e-12 for i,k in enumerate(("hit","gap","iou","overlap","half")))
            assert (box is not None)==bool(int(raw["valid"]))
            values[a]=dict(box=box,hit=g[0])
            checks.append(dict(**record,arm=a,valid=int(box is not None),hit=g[0],
                cx=center(box)[0] if box else None,cy=center(box)[1] if box else None,anchor=shift.get(a),
                dx=N*(center(box)[0]-x) if box else None,dy=N*(center(box)[1]-y) if box else None))
        rows.append((record,values,truth,shift))
    table("coordinates.csv",checks)
    return rows


def coefficient(x,y):
    # Last axis indexes observations, not covariates.
    z=x-x.mean(axis=-1,keepdims=True)
    scale=np.sum(z*z,axis=-1)
    b=np.divide((z*y).sum(axis=-1),scale,out=np.full_like(scale,np.nan),where=scale>1e-12)
    return y.mean(axis=-1)-b*x.mean(axis=-1),b


def bounds(vals):
    lo,hi=np.nanquantile(vals,[.025,.975])
    return float(lo),float(hi)


def paired(group,subset):
    pairs=[];individual=[]
    for a,b in PAIRS:
        items=[]
        for d,v,t,w in subset:
            left,right=v[a]["box"],v[b]["box"]
            if not left or not right:
                continue
            x0,y0=center(left)
            x1,y1=center(right)
            dx,dy=N*(x1-x0),N*(y1-y0)
            items.append(dict(**d,base=a,arm=b,dx=dx,dy=dy,dw=N*((right[2]-right[0])-(left[2]-left[0])),
                dh=N*((right[3]-right[1])-(left[3]-left[1])),da=area(right)-area(left),
                radial=N*(hypot(x1-.5,y1-.5)-hypot(x0-.5,y0-.5)),danchor=w[b]-w.get(a,0),
                change=v[b]["hit"]-v[a]["hit"],above=int(y1<min(z[1] for z in t)),below=int(y1>max(z[3] for z in t))))
        if len(items)<2:
            continue
        if group in ("rest","pilot"):
            individual.extend(items)
        ix=bootstrap([r["source"] for r in items])
        def col(key):
            return np.array([row[key] for row in items],float)
        for axis in ("dx","dy","dw","dh","da","radial"):
            y=col(axis)
            lo,hi=bounds(y[ix].mean(-1))
            record=dict(group=group,base=a,arm=b,n=len(items),axis=axis,mean=y.mean(),lo=lo,hi=hi,
                median=np.median(y),pos=(y>1e-10).sum(),neg=(y< -1e-10).sum(),tie=(np.abs(y)<=1e-10).sum())
            if axis in ("dx","dy"):
                x=(col("t"+axis[1])-.5)*N
                c,s=coefficient(x,y)
                cc,ss=coefficient(x[ix],y[ix])
                if np.isfinite(c):
                    record.update(intercept=c,slope=s,
                        ilow=bounds(cc)[0],ihigh=bounds(cc)[1],slow=bounds(ss)[0],shigh=bounds(ss)[1])
            pairs.append(record)
    return pairs,individual


def regress(items):
    output=[]
    for group in ("rest","single","pilot"):
        g=[r for r in items if r["base"]==R and r["arm"]==O and
           (r["part"]==group or group=="single" and r["part"]=="rest" and r["nbox"]==1)]
        ix=bootstrap([r["source"] for r in g])
        x=np.array([r["danchor"] for r in g])
        for sign,label in ((1,"parallel"),(-1,"orthogonal")):
            y=np.array([(r["dx"]+sign*r["dy"])/2 for r in g])
            c,s=coefficient(x,y)
            _,ss=coefficient(x[ix],y[ix])
            sl,sh=bounds(ss)
            output.append(dict(group=group,axis=label,n=len(g),mean_anchor=x.mean(),mean=y.mean(),
                eligible=(np.abs(x)>1e-9).sum(),same=(x*y>1e-9).sum(),opposite=(x*y< -1e-9).sum(),
                slope=s,lo=sl,hi=sh,rmse=np.sqrt(np.mean(y*y)),rmse_after=np.sqrt(np.mean((y-x)**2))))
    return output


def translated(group,rows):
    output=[]
    ix=bootstrap([d["source"] for d,v,t,w in rows])
    shifts=[("C",0,0,0)]+[(name,k,k*x,k*y) for k in (.5,1,2) for name,(x,y) in DIRS.items()]
    for arm in ACTIONS:
        expired()
        origin=np.array([geometry(v[arm]["box"],t) for d,v,t,w in rows])
        for direction,scale,dx,dy in shifts:
            moved=np.array([geometry(v[arm]["box"],t,dx,dy) for d,v,t,w in rows])
            p=dict(group=group,arm=arm,n=len(rows),direction=direction,step=scale,dx=dx,dy=dy,
                   outside=moved[:,5].sum(),clipped=moved[:,6].sum())
            for k,s in enumerate(("hit","gap","iou","overlap","half")):
                diff=moved[:,k]-origin[:,k]
                f=np.mean if k in (1,2) else np.sum
                p[s]=f(moved[:,k])
                p[s+"_delta"]=f(diff)
                if k in (0,2):
                    p[s+"_lo"],p[s+"_hi"]=bounds(f(diff[ix],1))
                    p[s+"_up"]=int((diff>1e-12).sum())
                    p[s+"_down"]=int((diff< -1e-12).sum())
            output.append(p)
    return output


def lost(items):
    result=[]
    for b in (O,M,R):
        sub=[v for v in items if v["part"]=="rest" and v["base"]==F and v["arm"]==b]
        for change in (-1,0,1):
            g=[v for v in sub if v["change"]==change]
            if not g:
                continue
            result.append(dict(base=F,arm=b,change=change,n=len(g),above=sum(x["above"] for x in g),
                below=sum(x["below"] for x in g),up=sum(x["dy"]< -1e-9 for x in g),
                down=sum(x["dy"]>1e-9 for x in g),
                **{k:float(np.mean([x[k] for x in g])) for k in ("dx","dy","dw","dh","da","tx","ty","area")}))
    return result


def main():
    rid,nh=parents()[:2]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_pointqa.py"))
    tests["test_drift"]()
    rows=collect(rid,nh)
    rest=[x for x in rows if x[0]["part"]=="rest"]
    pilot=[x for x in rows if x[0]["part"]=="pilot"]
    groups={"rest":rest,"pilot":pilot,"single":[x for x in rest if x[0]["nbox"]==1],
            "small":[x for x in rest if x[0]["area"]<=.01],"larger":[x for x in rest if x[0]["area"]>.01],
            "upper":[x for x in rest if x[0]["ty"]<.5],"lower":[x for x in rest if x[0]["ty"]>=.5]}
    groups.update({s:[x for x in rest if x[0]["source"]==s] for s in SOURCES})
    summaries=[];individual=[];metrics=[]
    for g,x in groups.items():
        expired()
        s,t=paired(g,x)
        summaries+=s
        individual+=t
    for row in summaries:
        if row["group"]=="rest" and row["axis"] in ("dx","dy"):
            metrics.append(metric("mmad.shift.rest","mmad",row["base"]+"-to-"+row["arm"],row["axis"],
                                  row["mean"],"grid","paired.csv"))
    table("paired.csv",summaries)
    table("changes.csv",individual)
    table("conditional.csv",lost(individual))
    table("exchange.csv",regress(individual))
    table("translation.csv",translated("rest",rest)+translated("pilot",pilot))
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),model="7B",rest=len(rest),pilot=len(pilot),
        tests=True,seed=2481,bootstrap=4096,groups={k:len(v) for k,v in groups.items()}))


if __name__=="__main__":
    main()
