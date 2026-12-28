"""Rebuild the A9 fit and gradient figure from verified aggregate tables."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET

from .locks import digest
from .score_io import check

NETS = {"m512":"MLP-512", "t320":"Transformer-320", "m1536":"MLP-1536"}
SEEDS = (42,17,2026)
TIMES = (96,192,288,384)
MODE = {"original":("#006960","3,072 distinct objects"),"repeat":("#bc4a21","768 objects repeated four times")}
INK, MUTED = "#172d43","#415769"


def table(d,meta,name):
    path=d/(name+".csv")
    check(path.resolve()==path and digest(path)==meta["outputs"][path.name],"changed "+name)
    with path.open() as stream:
        return list(csv.DictReader(stream))


def values(grid,grad):
    def indexed(rows,col,features):
        out={}
        for r in rows:
            key=(r["arch"],r["mode"],int(r["seed"]),int(r[col]))
            check(key not in out,"duplicate point")
            out[key]=tuple(float(r[k]) for k in features)
            check(all(math.isfinite(v) and 0<v<=100 for v in out[key]),"invalid loss or gradient")
        return out
    metrics=indexed(grid,"step",("first192_ce","ce"))
    training=indexed(grad,"end",("rms",))
    result={}
    for a in NETS:
        for m in MODE:
            for s in SEEDS:
                points={}
                for t in TIMES:
                    key=a,m,s,t
                    check(key in metrics and key in training,"missing endpoint")
                    points[t]=metrics[key]+training[key]
                for t,v in points.items():
                    result[a,m,s,t]=v
                check(sum(int(r["selected"]) for r in grid if (r["arch"],r["mode"],int(r["seed"]))==(a,m,s))==1,
                      "selection count")
            for s in SEEDS:
                check(result[a,m,s,96]==result[a,"original",s,96],"prefix mismatch")
    check(set(result)==set(metrics)==set(training),"grid coverage")
    return result


def checks(items):
    keys={}
    for r in items:
        if r["seed"]!="mean" or r["metric"]!="ce" or r["policy"] not in ("chosen","384"):
            continue
        k=r["arch"],r["mode"],r["policy"]
        x=float(r["value"])
        check(k not in keys and math.isfinite(x) and x>0,"invalid recheck")
        keys[k]=x
    check(not items or set(keys)=={(a,m,p) for a in NETS for m in MODE for p in ("384","chosen")},
          "missing recheck cells")
    return keys


def source(select,gradient,select_sha,gradient_sha,recheck=None,recheck_sha=None):
    def meta(d,sha):
        p=d/"summary.json"
        check(p.resolve()==p and digest(p)==sha, "receipt")
        return json.loads(p.read_bytes())
    sel=meta(select,select_sha)
    grad=meta(gradient,gradient_sha)
    check(sel["stage"]=="select" and sel["training"]==grad["source"],"training provenance")
    idx=values(table(select,sel,"grid"),table(gradient,grad,"segments"))
    verify={}
    if recheck:
        later=meta(recheck,recheck_sha)
        check(later["stage"]=="recheck" and later["training"]==grad["source"] and
              later["choice"]==digest(select/"seed_choices.json")==sel["outputs"]["seed_choices.json"],
              "recheck choice")
        verify=checks(table(recheck,later,"endpoints"))
    return idx,verify


def render(idx,verify):
    h=1050 if verify else 925
    root=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","width":"1344","height":str(h),
                            "viewBox":f"0 0 1344 {h}","role":"img","aria-labelledby":"title desc"})
    ET.SubElement(root,"title",id="title").text="A9. Training with new objects versus repeated views"
    ET.SubElement(root,"desc",id="desc").text=(
        "Mean and range over three initializations. The first two rows show loss on frozen "
        "training and checkpoint-selection panels. The third shows gradient norms by block.")
    canvas=ET.SubElement(root,"g",{"font-family":"DejaVu Sans, sans-serif"})
    def put(name,**kw):
        return ET.SubElement(canvas,name,{k.replace("_","-"):str(v) for k,v in kw.items()})
    def text(x,y,value,size=15,color=INK,side="start",bold=False):
        put("text",x=x,y=y,font_size=size,fill=color,text_anchor=side,
            font_weight="bold" if bold else "normal").text=str(value)
    def line(x1,y1,x2,y2,color,width=1,**kw):
        put("line",x1=x1,x2=x2,y1=y1,y2=y2,stroke=color,stroke_width=width,**kw)
    def point(x,y,col,m):
        if m=="original":
            put("circle",cx=x,cy=y,r=4.6,stroke="white",stroke_width=1.2,fill=col)
        else:
            put("rect",x=x-4.4,y=y-4.4,width=8.8,height=8.8,fill=col,stroke="white",stroke_width=1)
    put("rect",width=1344,height=h,fill="#f7f9fb")
    text(35,37,"A9    /    TRAINING CURVES",14,MUTED,bold=True)
    text(35,78,"New objects and repeated views at equal training exposure",30,bold=True)
    for i,(m,(color,name)) in enumerate(MODE.items()):
        x=(36,330)[i]
        line(x,114,x+42,114,color,3,stroke_dasharray="7 4" if i else "none")
        point(x+21,114,color,m)
        text(x+54,119,name,16)
    text(1304,119,"Mean and range across seeds 42, 17 and 2026",16,MUTED,"end")
    for i,a in enumerate(NETS):
        x=367+374*i
        text(x,165,NETS[a],19,INK,"middle",True)
    specs=(("Train CE","192 fixed objects",.2,1.,.2),
           ("Selection CE","576 other objects",.8,1.2,.1),
           ("Gradient norm","RMS over 96 steps",1.,5.,1.))
    for j,(title,detail,lo,hi,inc) in enumerate(specs):
        actual=[v[j] for v in idx.values()]
        lo=min(lo,math.floor(min(actual)/inc)*inc)
        hi=max(hi,math.ceil(max(actual)/inc)*inc)
        if (hi-lo)/inc>7.1:
            inc=round((hi-lo)/inc/5)*inc
            hi=lo+math.ceil((hi-lo)/inc)*inc
        y0=187+j*222
        text(32,y0+66,title,17,INK,bold=True)
        text(32,y0+93,detail,14,MUTED)
        def height(v):
            return round(y0+157-(v-lo)*145/(hi-lo),2)
        for i,a in enumerate(NETS):
            x0=220+374*i
            xs=[x0+10+82*n for n in range(4)]
            put("rect",x=x0-9,y=y0-5,width=337,height=187,rx=9,fill="white")
            for n in range(round((hi-lo)/inc)+1):
                t=lo+n*inc
                y=height(t)
                line(x0,y,x0+305,y,"#dce5ec")
                text(x0-13,y+5,f"{t:.1f}",14,MUTED,"end")
            for x,t in zip(xs,TIMES):
                text(x,y0+179,t,13,MUTED,"middle")
            labels=[]
            for m,(color,_) in MODE.items():
                seq=[[idx[a,m,s,t][j] for s in SEEDS] for t in TIMES]
                mean=[fmean(z) for z in seq]
                ys=list(map(height,mean))
                def path(coords):
                    return " ".join(f"{x},{y}" for x,y in coords)
                upper=[height(max(z)) for z in seq]
                lower=[height(min(z)) for z in seq]
                put("polygon",points=path([*zip(xs,upper),*zip(xs[::-1],lower[::-1])]),
                    fill=color,fill_opacity=.14)
                put("polyline",points=path(zip(xs,ys)),fill="none",stroke=color,
                    stroke_width=2.7,stroke_dasharray="7 4" if m=="repeat" else "none")
                for k,x in enumerate(xs):
                    line(x,upper[k],x,lower[k],color,1.3)
                    if k or m=="original":
                        point(x,ys[k],color,m)
                labels.append((ys[-1],mean[-1],color))
            labels.sort()
            mid=(labels[0][0]+labels[1][0])/2
            for z,(y,value,color) in enumerate(labels):
                label_y=min(y,mid-9) if not z else max(y,mid+9)
                text(xs[-1]+10,label_y+5,f"{value:.3f}" if j<2 else f"{value:.2f}",
                     13,color,bold=True)
    text(757,854,"Optimizer step",15,MUTED,"middle",True)
    if verify:
        y=888
        line(32,y-13,1306,y-13,"#d0dfe5")
        text(32,y+12,"Recheck CE",17,INK,bold=True)
        text(32,y+36,"576 held-out objects",14,MUTED)
        for i,a in enumerate(NETS):
            x=367+374*i
            text(x,y+12,"Step 384     /     Selected per seed",14,MUTED,"middle")
            for n,(m,(col,_)) in enumerate(MODE.items()):
                z=y+39+n*25
                point(x-106,z-5,col,m)
                text(x-34,z,f"{verify[a,m,'384']:.3f}",16,col,"end",True)
                text(x+64,z,f"{verify[a,m,'chosen']:.3f}",16,col,"middle",True)
    text(35,h-27,"Real-IAD   /   8 objects per update   /   3 questions per object   /   64 query and 16 reference visual tokens",14,MUTED)
    return ET.tostring(root,encoding="unicode")+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("select","gradient","recheck"):
        p.add_argument("--"+k,type=Path,required=k!="recheck")
        p.add_argument("--"+k+"-sha",required=k!="recheck")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check(bool(a.recheck)==bool(a.recheck_sha),"paired recheck arguments")
    svg=render(*source(a.select,a.gradient,a.select_sha,a.gradient_sha,a.recheck,a.recheck_sha))
    with a.out.open("x") as f:
        f.write(svg)
    print(digest(a.out))


if __name__=="__main__":
    main()
