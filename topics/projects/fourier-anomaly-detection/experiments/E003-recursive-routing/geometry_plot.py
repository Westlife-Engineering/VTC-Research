"""Plot all eight R108 geometry interventions and the two frozen half-loss tests."""
from html import escape
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

from control import lock
from detector_frontier import derived
import frontier as f


SIZES = {"VisA":(506,842,674), "MVTec":(60,629,236)}
LABELS = {"VisA":"VisA", "MVTec":"MVTec AD"}
MOVES = {"W":"Window grouping","R":"Vision positions","L":"Language positions",
         "total":"All three changes","half_window":"Window share over half",
         "half_recovery":"Recovery over half"}
NAVY, MUTED, TEAL, RUST = "#163550", "#456175", "#006f63", "#ad4517"
PALE, LINE = "#edf3f5", "#cfdee6"
W, H = 1310, 960


def collect():
    audit, rows, effects = {}, {}, {}
    for kind, target, index in (("cells",rows,"arm"),("effects",effects,"term")):
        for z in derived(audit,"D108j",kind):
            assert z["product"] == "ALL"
            ds, mode, metric, name = (z[k] for k in ("dataset","mode","metric",index))
            if kind == "cells":
                if (mode,metric) not in (("own","recall"),("own","tiny_recall"),("own","fpr"),("fixed","recall")):
                    continue
                name = int(name.removeprefix("m108_"),2)
                assert 0 <= name < 8 and z["arm"] == f"m108_{name:03b}"
            elif (mode,metric) != ("own","recall") or name not in MOVES:
                continue
            n = SIZES[ds][{"tiny_recall":0,"recall":1,"fpr":2}[metric]]
            assert int(z["n"]) == n and int(z["valid"]) == 2000
            key = (ds,mode,metric,name) if kind == "cells" else (ds,name)
            assert key not in target
            lo,p,hi = [float(z[k]) for k in ("lo","point","hi")]
            assert lo <= hi and all(math.isfinite(v) for v in (lo,p,hi))
            if kind == "cells":
                count = round(p*n/100)
                assert 0 <= count <= n and abs(100*count/n-p) < 1e-4
                target[key] = lo,p,hi,count
            else:
                target[key] = lo,p,hi
    assert len(rows) == 64 and len(effects) == 12
    for ds in SIZES:
        x = [rows[ds,"own","recall",j][1] for j in range(8)]
        z = {k:effects[ds,k][1] for k in MOVES}
        assert abs((x[7]-x[0])-z["total"]) < 5e-4
        assert abs(sum(z[k] for k in "WRL")-z["total"]) < 5e-4
        assert abs(z["half_window"]-(z["total"]/2-z["W"])) < 5e-4
        assert abs(z["half_recovery"]-(x[3]-(x[7]+x[0])/2)) < 5e-4
    return rows,effects,audit


def draw(rows, effects):
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
            '<title id="title">Identical image pixels under eight geometry choices</title>',
            '<desc id="desc">Each row is one setting for local windows, vision rotary coordinates and language positions. The lower panels report paired all-defect recall contrasts in percentage points.</desc>',
            '<g font-family="DejaVu Sans, Arial, sans-serif">']
    put = body.append
    def rect(x,y,w,h,c):
        put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def txt(x,y,s,n=15,c=NAVY,b=False,a="start"):
        put(f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="{n}" fill="{c}" font-weight="{700 if b else 400}">{escape(str(s))}</text>')
    def ci(x,y,interval,color):
        l,p,h = [round(x(r),2) for r in interval[:3]]
        put(f'<line x1="{l}" x2="{h}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2.4"/>')
        put(f'<circle cx="{p}" cy="{y}" r="5.5" fill="{color}"/>')

    rect(0,0,W,H,"white")
    rect(0,0,W,6,TEAL)
    txt(36,43,"Identical pixels, eight ways to place them",29,NAVY,True)
    txt(36,74,"A 336 × 336 image yields 576 patches and 144 visual rows throughout. Only the three geometry settings vary.",17,MUTED)
    rect(36,96,W-72,68,PALE)
    txt(52,123,"W   Local windows",16,NAVY,True)
    txt(323,123,"R   Vision rotary positions",16,NAVY,True)
    txt(670,123,"L   Language positions and suffix",16,NAVY,True)
    txt(52,149,"0   Native geometry",15,TEAL,True)
    txt(323,149,"1   Sparse large-grid geometry",15,RUST,True)
    txt(670,149,"Only W changes patch grouping and order.",15,MUTED)

    order = [0,1,2,3,4,5,6,7]
    for j in order:
        top = 256+37*j
        if j in (0,7):
            rect(36,top-17,W-72,33,"#e7f4f0" if j==0 else "#f9ede6")
        elif j == 3:
            rect(36,top-17,W-72,33,PALE)
        for k,bit in enumerate(f"{j:03b}"):
            txt(58+43*k,top+5,bit,18,TEAL if bit=="0" else RUST,True,"middle")
    for k,bit in enumerate("WRL"):
        txt(58+43*k,209,bit,16,NAVY,True,"middle")
    for i,(ds,(tiny,n,normal)) in enumerate(SIZES.items()):
        left = 184+554*i
        def x(v):
            return left+v*2.11
        txt(left,195,f"{LABELS[ds]}    /    {n} defects, {tiny} tiny, {normal} normals",16,NAVY,True)
        txt(left,218,"All-defect recall (%)",14,MUTED)
        for tick in (0,50,100):
            pos=x(tick)
            txt(pos,235,tick,12,MUTED,False,"middle")
            rect(pos,240,.9,292,LINE)
        for label,pos in (("Hits",277),("Fixed",353),("Tiny",421),("FP",494)):
            txt(left+pos,229,label,14,MUTED,True,"end")
        for j in order:
            top=256+j*37
            col = RUST if j & 4 else TEAL
            z = rows[ds,"own","recall",j]
            ci(x,top,z,col)
            for q,pos in ((z[3],277),(rows[ds,"fixed","recall",j][3],353),
                          (rows[ds,"own","tiny_recall",j][3],421),(rows[ds,"own","fpr",j][3],494)):
                txt(left+pos,top+5,q,16,NAVY,j in (0,3,7),"end")
    txt(37,561,"Hits, Tiny and FP use each method’s own normal calibration. Fixed counts all defects detected with the 000 cut.",15,MUTED)
    rect(36,580,W-72,1,LINE)
    txt(36,613,"How much of the loss follows each change?",22,NAVY,True)
    txt(36,641,"The first three rows average over all six orders. They sum to the 111 minus 000 contrast, in percentage points.",15,MUTED)
    for j,(_,label) in enumerate(MOVES.items()):
        y = 680+33*j
        if j in (3,4,5):
            rect(36,y-15,W-72,30,PALE if j==3 else "#fff8ed")
        txt(48,y+5,label,15,NAVY,j==3)
    peak=max(1.,max(abs(v) for vs in effects.values() for v in vs))
    extent=math.ceil(peak/5)*5
    for i,ds in enumerate(SIZES):
        left=271+507*i
        def axis(v):
            return left+131+v*131/extent
        for tick in (-extent,0,extent):
            pos=axis(tick)
            rect(pos,664,1.2,198,MUTED if not tick else LINE)
            txt(pos,879,f"{tick:+d}" if tick else "0",12,MUTED,False,"middle")
        txt(left+473,665,LABELS[ds],14,NAVY,True,"end")
        for j,key in enumerate(MOVES):
            y=680+33*j
            z=effects[ds,key]
            ci(axis,y,z,TEAL if z[1] >= 0 else RUST)
            txt(left+473,y+5,f"{z[1]:+.2f}  [{z[0]:+.2f}, {z[2]:+.2f}]",14,NAVY,j==3,"end")
    txt(37,912,"The last two tests require positive margins. They compare the W loss and the 111 → 011 recovery with half the total loss.",15,NAVY)
    txt(37,938,"Lines show pointwise 95% intervals from 2,000 paired group resamples, including normal recalibration. Development A only.",14,MUTED)
    put("</g></svg>")
    xml = "\n".join(body)+"\n"
    ElementTree.fromstring(xml)
    return xml


def render(tag):
    assert tag=="D108j"
    data, effects, sources = collect()
    out = f.BASE/"figures"/(tag+".svg")
    chart = draw(data,effects)
    if out.exists():
        assert out.read_text()==chart
    else:
        out.write_text(chart)
    record=dict(command='"$PY" -B geometry_plot.py '+tag,source=sources,
                script=f.digest(Path(__file__)),figure=f.digest(out))
    meta=out.with_suffix(".json")
    if meta.exists():
        assert json.loads(meta.read_text())==record
    else:
        meta.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(tag,len(data),len(effects),record["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        render(sys.argv[1])
