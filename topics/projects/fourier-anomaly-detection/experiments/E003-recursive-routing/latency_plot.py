"""Render one locked paired cohort at a time. All values come from accepted compact exports."""
from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree as XML

import frontier as f
from control import lock

INK="#122b3f"
SUB="#526776"
PASS="#087463"
FAIL="#ae3a2a"
LINE="#d9e3e5"
FULL="#364e67"
MID="#1d5a99"
ROW=35
PW=253
W=1336
START=173
SCALE=(.75,1.25)
X=(276,628)
LABEL=("Tiny","All","FP")*2
HITS=(936,996,1056,1132,1192,1252)


def counts(reference):
    return tuple(y-int(lim*n//100)*s for y,n,lim,s in
                 zip(reference,f.DEN,f.SLACK,f.ORIENT,strict=True))


def collect(tag):
    audit={}
    times,quality=f.timing(audit,tag)
    ratios={r["candidate"]:r for r in f.source(audit,"S"+tag,"ratios")
            if r["reference"]=="Full" and r["dataset"]=="mixed"}
    assert len(times)==len(quality)==len(ratios)+1
    assert counts(quality[f.P])==(218,431,26,43,427,7)
    rows=[]
    for a in sorted(quality,key=lambda k:(float(times[k]["p50_ms"]),k)):
        r=ratios.get(a)
        assert (r is None)==(a=="Full")
        vals,clocks=[],[]
        for key in ("p50","p95"):
            m=float(times[a][key+"_ms"])
            z=(1.,1.,1.) if not r else tuple(float(r[key+"_"+k]) for k in ("point","lo","hi"))
            assert abs(z[0] - m/float(times["Full"][key+"_ms"])) < 3.e-6
            assert (not r or int(r[key+"_valid"])==2000) and z[1]<=z[2]
            vals.append(z)
            clocks.append(m)
        passes=f.guard(quality[a],quality[f.P])
        both=passes and vals[0][0]<=.9 and vals[1][0]<=1.05
        assert all(abs(z[0]-lim)>1e-6 for z,lim in zip(vals,(.90,1.05))),"use unrounded source"
        rows.append((a,quality[a],passes,both,vals,clocks))
    return rows,audit


def svg(tag,rows):
    end=START+ROW*len(rows)
    height=end+92
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc">',
           f'<title id="title">{tag} | Paired request latency and detection on development A</title>',
           '<desc id="desc">Markers show latency relative to Full on matched requests. Red numbers exceed a time or quality limit. Each row also gives milliseconds and raw counts.</desc>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" font-variant-numeric="tabular-nums">']
    add=lines.append
    def rect(x,y,w,h,fill):
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
    def label(x,y,txt,color=INK,sz=14,weight=400,align="start"):
        add(f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{sz}" font-weight="{weight}" text-anchor="{align}">{escape(str(txt))}</text>')
    def line(x,y,u,v,c=LINE,n=1,dash=False):
        s=' stroke-dasharray="4 3"' if dash else ''
        add(f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" stroke="{c}" stroke-width="{n}"{s}/>')
    def dot(x,y,color,r=5):
        add(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{color}"/>')
    def to(x,z):
        return x+PW*(z-lo)/(hi-lo)
    ratios=[v for r in rows for t in r[4] for v in t]
    lo=min(SCALE[0],math.floor(min(ratios)*20)/20)
    hi=max(SCALE[1],math.ceil(max(ratios)*20)/20)
    rect(0,0,W,height,"#ffffff")
    rect(0,0,W,70,INK)
    label(29,31,"E003   /   "+tag+"     Request time and detection", "#ffffff",22,700)
    label(30,54,"Development A    •    RTX 3090    •    one image per request    •    200 images × 2 passes per method    •    complete requests","#c6dae2",14)
    label(W-28,29,"PASS BOTH SCREENS","#aceada",12,700,"end")
    label(W-28,55,f'{sum(int(r[3]) for r in rows)} / {len(rows)}',"#ffffff",21,700,"end")
    rect(0,70,W,START-70,"#f0f5f7")
    label(29,101,"Method",INK,16,700)
    label(29,128,"Sorted by median time",SUB,13)
    label(29,151,"Within cohort",SUB,13)
    for j,(x,k,cap) in enumerate(zip(X,("P50","P95"),(.90,1.05),strict=True)):
        label(x-61,101,k+"   /   Full   ≤   "+f'{cap:.2f}',INK,16,700)
        label(x-36,151,"ms",SUB,13,600,"middle")
        for v in (lo,1.,hi):
            label(to(x,v),151,f'{v:.2f}',SUB,12,400,"middle")
        label(to(x,cap),127,f'{cap:.2f}',PASS,13,700,"middle")
    thresholds=counts(next(r[1] for r in rows if r[0]==f.P))
    for j,ds in enumerate(("VisA","MVTec AD")):
        label(HITS[1+3*j],101,ds,INK,16,700,"middle")
    for k,x in enumerate(HITS):
        label(x,127,LABEL[k],SUB,13,600,"middle")
        label(x,151,("≥" if f.ORIENT[k]==1 else "≤")+str(thresholds[k]),PASS,13,700,"middle")
    for i,r in enumerate(rows):
        y=START+ROW*i
        if r[3]:
            rect(16,y,W-32,ROW,"#e1f6ee")
        elif i%2:
            rect(16,y,W-32,ROW,"#f5f8fa")
        if r[2]:
            rect(16,y+2,4,ROW-4,PASS)
    for x,cap in zip(X,(.90,1.05)):
        for value in (lo,1.,hi):
            line(to(x,value),START-13,to(x,value),end,LINE if value!=1 else "#99afb9")
        line(to(x,cap),START-38,to(x,cap),end,PASS,1.6,True)
    for x in (202,555,899,1094):
        line(x,84,x,end)
    for i,(a,q,passed,both,ratios,ms) in enumerate(rows):
        y=START+i*ROW+ROW//2
        add("<g><title>"+escape(a+"    "+"    ".join(f"{k} {z[0]:.4f} [{z[1]:.4f}, {z[2]:.4f}]" for k,z in zip(("P50","P95"),ratios)))+"</title>")
        label(29,y+5,a,INK,13 if len(a)>18 else 14,600 if passed else 400)
        for x,(point,left,right),t,cap in zip(X,ratios,ms,(.90,1.05),strict=True):
            col=MID if a=="Full" else PASS if point<=cap else FAIL
            line(to(x,left),y,to(x,right),y,col,2.8)
            for boundary in (left,right):
                line(to(x,boundary),y-5,to(x,boundary),y+5,col,1.6)
            dot(to(x,point),y,col,4.5)
            label(x-14,y+5,f"{t:.2f}",col,14,500,"end")
        for x,value,limit,d in zip(HITS,q,thresholds,f.ORIENT,strict=True):
            ok=d*(value-limit)>=0
            label(x,y+5,value,INK if ok else FAIL,14,500 if ok else 700,"middle")
        add("</g>")
    line(16,end,W-16,end)
    label(29,end+24,"Dots show ratios to Full. Whiskers give paired 95% intervals. Dashed lines mark time limits. A green bar flags all six P61 quality checks passed.",SUB,13)
    label(29,end+47,"Tiny and All count detected anomalies. FP counts false alarms. VisA denominators are 506, 842, 674. MVTec AD denominators are 60, 629, 236.",SUB,13)
    label(29,end+70,"Both screens use point estimates only. Parent comparisons, practical gains and review on held-out groups are separate requirements.",SUB,13)
    lines.extend(["</g>","</svg>"])
    data="\n".join(lines)+"\n"
    XML.fromstring(data)
    return data


def render(tag):
    assert tag in ("TA01","TA03","TA05")
    rows,source=collect(tag)
    path=f.BASE/"figures"
    path.mkdir(exist_ok=True)
    file=path/(tag+".svg")
    body=svg(tag,rows)
    meta=path/(tag+".json")
    if file.exists():
        assert body==file.read_text()
    else:
        file.write_text(body)
    spec=dict(command='"$PY" -B latency_plot.py '+tag,source=source,
              script=f.digest(Path(__file__)),figure=f.digest(file))
    if meta.exists():
        assert json.loads(meta.read_text())==spec
    else:
        meta.write_text(json.dumps(spec,indent=2,sort_keys=True)+"\n")
    print(tag,len(rows),spec["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        for opt in sys.argv[1:]:
            render(opt)
