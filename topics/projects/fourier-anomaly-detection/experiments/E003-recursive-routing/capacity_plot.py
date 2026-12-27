"""Product-wise effects of frozen versus reallocated false positives, D134."""
from html import escape
from pathlib import Path
import json
import sys
from xml.etree import ElementTree as xml

from control import lock
from detector_frontier import derived
import frontier as f


W,H=1500,865
INK,MUTED,LINE="#13334b","#4c6576","#d9e5e9"
UP,DOWN="#007466","#b24120"
METHODS=(("r69_mad","own"),("pool69","fixed"),("pool69","pooled"))


def collect(tag):
    proof={}
    data=derived(proof,tag,"products")
    summary=derived(proof,tag,"summary")
    stats={}
    for d,num in (("VisA",12),("MVTec",15)):
        rows={}
        for x in data:
            method=(x["arm"],x["mode"])
            if x["dataset"]==d and method in METHODS:
                r=rows.setdefault(x["product"],{})
                assert method not in r
                r[method]=x
        assert len(rows)==num
        out=[]
        for name,row in sorted(rows.items()):
            alg=[row[k] for k in METHODS]
            assert len({(v["tiny"],v["normal"]) for v in alg})==1
            h=[int(v["tiny_tp"]) for v in alg]
            n=int(alg[0]["tiny"])
            false=[int(v["fp"]) for v in alg]
            assert false[0]==false[1] and all(0<=x<=n for x in h)
            out.append((name,n,h[1]-h[0],h[2]-h[1],false[0],false[2],int(alg[0]["normal"])))
        totals=[]
        for arm,mode in METHODS:
            rec,=[r for r in summary if (r["arm"],r["mode"],r["dataset"])==(arm,mode,d)]
            for k in ("normal","positive","tiny","tp","tiny_tp","fp"):
                assert int(rec[k])==sum(int(z[arm,mode][k]) for z in rows.values())
            totals.append((int(rec["tiny_tp"]),int(rec["fp"])))
        assert len(set(fp for _,fp in totals))==1
        assert sum(r[2] for r in out)==totals[1][0]-totals[0][0]
        assert sum(r[3] for r in out)==totals[2][0]-totals[1][0]
        stats[d]=out,totals
    return stats,proof


def draw(data):
    buf=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t desc" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         '<title id="t">What changes when products can trade false alarms?</title>',
         '<desc id="desc">Development A only. Count differences for tiny anomalies in two hindsight settings, with all normal and tiny denominators.</desc>',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         '<g font-family="DejaVu Sans,Arial,sans-serif">']
    def label(x,y,s,size=16,anchor="start",color=INK,bold=False):
        weight=700 if bold else 400
        buf.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
    def line(x,y,u,v,color=LINE):
        buf.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" fill="none"/>')
    def bar(x,y,q,n):
        assert abs(q)<=28
        if not n:
            label(x,y,"–",16,"middle",MUTED)
        elif not q:
            label(x,y,"0",15,"middle",MUTED)
        else:
            w=abs(q)*2.5
            u=x if q>0 else x-w
            c=UP if q>0 else DOWN
            buf.append(f'<rect x="{u}" y="{y-12}" width="{w}" height="12" rx="2" fill="{c}"/>')
            offset=w+5 if q>0 else -w-5
            label(x+offset,y,f"{q:+d}",15,"start" if q>0 else "end",c,True)
    label(32,45,"What changes when products can trade false alarms?",31,bold=True)
    label(1468,43,"E003   /   D134   /   A",17,"end",UP,True)
    label(32,80,"1   Replace the R69 language score with its two-peak score at the same false-positive count in each product.",19,color=MUTED)
    label(32,111,"2   Use labels to reassign false positives across products. Keep the total fixed and detect at least as many anomalies as R69 overall.",18,color=MUTED)
    for x,ds in ((32,"VisA"),(778,"MVTec")):
        vals,tot=data[ds]
        normal=sum(r[-1] for r in vals)
        nt=sum(r[1] for r in vals)
        title="MVTec AD" if ds=="MVTec" else ds
        label(x,163,title,24,bold=True)
        label(x+690,162,f"{nt} tiny anomalies    ·    {tot[0][1]} false positives / {normal} normal",17,"end",INK)
        line(x,180,x+690,180)
        for mid,name in ((0,"Product"),(138,"Tiny n"),(274,"1   Fixed   Δ tiny"),(470,"2   Reassign   Δ tiny"),(647,"FP / n")):
            label(x+mid,208,name,16,"middle" if mid else "start",MUTED,True)
        for j,(name,n,q,r,b,a,nn) in enumerate(vals):
            y=241+j*33
            line(x,y+10,x+690,y+10)
            label(x,y,name)
            label(x+138,y,str(n),16,"middle")
            bar(x+274,y,q,n)
            bar(x+470,y,r,n)
            label(x+647,y,f"{b} → {a} / {nn}",15,"middle",INK if a!=b else MUTED,a!=b)
        n0,n1,n2=[v[0] for v in tot]
        label(x,760,"Tiny detections",18,bold=True)
        label(x+274,760,f"{n0} → {n1}   ({n1-n0:+d})",19,"middle",INK,True)
        label(x+470,760,f"{n1} → {n2}   ({n2-n1:+d})",19,"middle",INK,True)
    line(751,134,751,772)
    line(32,789,1468,789)
    label(32,819,"Bars show changes in counts at each step. A dash means no tiny examples. The last column shows false positives before and after, with the normal count.",16,color=MUTED)
    label(32,848,"Both steps use labels from A. These are bounds on the observed sample. The second step shows one feasible allocation. Other ties may exist.",16,color=MUTED)
    buf.append("</g></svg>")
    body="\n".join(buf)+"\n"
    xml.fromstring(body)
    return body


def render(tag):
    assert tag=="D134"
    data,proof=collect(tag)
    out=f.BASE/"figures"/(tag+".svg")
    body=draw(data)
    if out.exists():
        assert out.read_text()==body
    else:
        out.write_text(body)
    meta=out.with_suffix(".json")
    record=dict(command='"$PY" -B capacity_plot.py '+tag,source=proof,
                script=f.digest(Path(__file__)),figure=f.digest(out))
    if meta.exists():
        assert json.loads(meta.read_text())==record
    else:
        meta.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(tag,record["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        render(sys.argv[1])
