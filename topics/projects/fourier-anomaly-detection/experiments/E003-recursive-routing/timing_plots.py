"""Draw one complete A run, or one implementation diagnostic. No clocks are pooled across runs."""
from __future__ import annotations
from html import escape
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree as XML

from control import lock
from detector_frontier import derived
import frontier as f
import latency_plot as lp
import mask_plan as mp


def collect(tag, report="D126j"):
    audit={}
    arms=derived(audit,report,"arms")
    contrast=derived(audit,report,"pairs")
    decisions=derived(audit,report,"decision")
    first=f.source(audit,tag,"passes")
    # Require a direct edge in the registered ancestry before mixing files.
    manifest=json.loads((f.BASE/report/"source.json").read_text())
    study=manifest["sources"][report+"/summary.json"]["source"]
    parent=next(a["run"] for k,a in audit.items() if k.endswith("/passes.csv"))
    assert parent in json.loads((f.BASE/"runs"/(study+".json")).read_text())["parent_run_ids"]
    mixed={r["arm"]:r for r in arms if r["dataset"]=="mixed"}
    t={r["arm"]:r for r in first if r["pass_id"]=="both"}
    assert set(mixed)==set(t)==set(mp.ARMS)
    for a,r in mixed.items():
        assert int(t[a]["observed"])==int(r["observations"])==400
        for q in ("p50","p95"):
            assert abs(float(t[a][q+"_ms"])-float(r[q+"_point"])) < .00021
            assert int(r[q+"_valid"])==2000
    pairs={(r["candidate"],r["reference"]):r for r in contrast
           if (r["dataset"],r["filter"],r["direction"])==("mixed","all","both")}
    assert set(pairs)==set(map(tuple,mp.PAIRS))
    for (a,b),r in pairs.items():
        assert int(r["observations"])==400
        for q in ("p50","p95"):
            x,y=[float(mixed[v][q+"_point"]) for v in (a,b)]
            assert abs(x/y-float(r["ratio_"+q+"_point"]))<3.e-6
            assert abs(x-y-float(r["delta_"+q+"_point"]))<.0003
    assert {r["reference"] for r in decisions}==set(mp.PROBES)
    for d in decisions:
        a,b=d["candidate"],d["reference"]
        assert a==mp.opt(b)
        assert abs(float(d["saved_ms"])+float(pairs[a,b]["delta_p50_point"]))<.00021
    return mixed,pairs,audit


def comparison(tag,arms,pairs):
    """Dots are measured quantiles. The interval column uses paired resampling."""
    w,h=1336,701
    doc=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
         f'<title id="title">{tag} | Request latency with equal backend optimizations</title>',
         '<desc id="desc">Every algorithm reuses masks inside each request. Five are also timed without changes. Two have a third timing with only the boundaries transferred once.</desc>',
         '<g font-family="DejaVu Sans, Arial, sans-serif" font-variant-numeric="tabular-nums">']
    emit=doc.append
    def text(x,y,s,color=lp.INK,sz=14,bold=False,align="start"):
        emit(f'<text x="{x}" y="{y}" fill="{color}" font-size="{sz}" font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(str(s))}</text>')
    def rect(x,y,width,height,c):
        emit(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>')
    def line(x,y,u,v,c=lp.LINE,t=1):
        emit(f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" stroke="{c}" stroke-width="{t}"/>')
    def marker(x,y,color,style):
        if style=="bounds":
            rect(x-4,y-4,8,8,color)
        else:
            emit(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')
    def ms(a,q="p50"):
        return float(arms[a][q+"_point"])
    native,bounds,reuse=lp.FULL,"#b0501c",lp.PASS
    rect(0,0,w,h,"#fff")
    rect(0,0,w,74,lp.INK)
    text(28,32,"E003   /   "+tag+"     How much time does mask reuse save?","#ffffff",22,True)
    text(29,56,"Development A    •    RTX 3090    •    200 images × 2 passes    •    complete RGB-to-score requests    •    batch size 1","#c6dae2",14)
    rect(0,74,w,82,"#f0f5f7")
    for x,name,c,mode in [(40,"Original",native,"native"),(155,"Read bounds once",bounds,"bounds"),(350,"Reuse masks",reuse,"reuse")]:
        marker(x,98,c,mode)
        text(x+12,103,name,c,14,True)
    text(645,104,"Median time in ms",lp.INK,15,True,"end")
    text(28,139,"Method",lp.INK,15,True)
    vals=[ms(a) for a in arms]
    step=max(10,10*math.ceil((max(vals)-min(vals))/50))
    lo=math.floor(min(vals)/step)*step
    hi=math.ceil(max(vals)/step)*step
    hi=max(hi,lo+step)
    def xof(v):
        return 215+412*(v-lo)/(hi-lo)
    for x,s in ((739,"Original"),(825,"Bounds"),(905,"Reuse"),(1003,"Reuse P95")):
        text(x,139,s,lp.SUB,14,True,"end")
    text(836,104,"Request times  /  ms",lp.INK,15,True,"middle")
    text(1169,104,"Reuse vs original",lp.INK,15,True,"middle")
    text(1169,139,"Median change, 95% interval  /  ms",lp.SUB,14,True,"middle")
    items=sorted(mp.BASE,key=lambda a:ms(mp.opt(a)))
    for i,a in enumerate(items):
        if i%2:
            rect(15,156+39*i,w-30,39,"#f5f8fa")
    for x in (183,664,1026):
        line(x,114,x,585)
    for v in range(lo,hi+1,step):
        text(xof(v),139,v,lp.SUB,13,False,"middle")
        line(xof(v),151,xof(v),585)
    for i,a in enumerate(items):
        y=176+39*i
        opt=mp.opt(a)
        text(28,y+5,a,lp.INK,14,a in mp.PROBES)
        pos=[(opt,0,reuse,"reuse")]
        for x in (739,825):
            if x==739 and a not in mp.NATIVE or x==825 and a not in mp.PROBES:
                text(x,y+5,"–",lp.SUB,14,False,"end")
        if a in mp.NATIVE:
            text(739,y+5,f"{ms(a):.2f}",native,14,False,"end")
            line(xof(ms(a)),y-5,xof(ms(opt)),y+5,"#acc1c4",2)
            pos=[(opt,5,reuse,"reuse"),(a,-5,native,"native")]
            r=pairs[opt,a]
            left,point,right=[float(r["delta_p50_"+k]) for k in ("lo","point","hi")]
            assert int(r["delta_p50_valid"])==2000 and left<=right
            text(1169,y+5,f"{point:+.2f}   [{left:+.2f}, {right:+.2f}]",lp.INK,14,a in mp.PROBES,"middle")
        else:
            text(1169,y+5,"–",lp.SUB,14,False,"middle")
        if a in mp.PROBES:
            pos.append((mp.step(a),0,bounds,"bounds"))
            text(825,y+5,f"{ms(mp.step(a)):.2f}",bounds,14,False,"end")
        text(905,y+5,f"{ms(opt):.2f}",reuse,14,True,"end")
        text(1003,y+5,f'{ms(opt,"p95"):.2f}',reuse,14,False,"end")
        for arm,offset,color,mode in pos:
            marker(xof(ms(arm)),y+offset,color,mode)
    line(16,585,w-16,585)
    text(29,612,"The change is P50 with mask reuse minus the original P50. Negative values mean time saved. Paired intervals use 2,000 group resamples.",lp.SUB,14)
    text(29,638,"Bounds reads both boundary arrays once per request. Reuse also builds the two masks once. Dashes mark versions without a timing.",lp.SUB,14)
    text(29,664,"Full reads 576 visual rows. Other methods read 192. The timing checks compare scores on the measured images only. No new holdout was used.",lp.SUB,14)
    emit("</g></svg>")
    body="\n".join(doc)+"\n"
    XML.fromstring(body)
    return body


def render(tag,report="D126j"):
    assert tag in ("TA07","TA10")
    if tag=="TA07":
        rows,audit=lp.collect(tag)
        assert {"ag_random_16","r94_11","b109_Hnormal","b109_H_short","b109_L_short"}<=set(r[0] for r in rows)
        body=lp.svg(tag,rows)
    else:
        arms,pairs,audit=collect(tag,report)
        body=comparison(tag,arms,pairs)
    path=f.BASE/"figures"/(tag+".svg")
    if path.exists():
        assert body==path.read_text()
    else:
        path.write_text(body)
    includes=["latency_plot.py","frontier.py","detector_frontier.py","mask_plan.py"]
    spec=dict(command='"$PY" -B timing_plots.py '+tag,source=audit,
              dependencies={k:f.digest(f.E/k) for k in includes},
              script=f.digest(Path(__file__)),figure=f.digest(path))
    meta=path.with_suffix(".json")
    if meta.exists():
        assert json.loads(meta.read_text())==spec
    else:
        meta.write_text(json.dumps(spec,indent=2,sort_keys=True)+"\n")
    print(tag,len(audit),spec["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        render(*sys.argv[1:])
