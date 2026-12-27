"""A decomposition and the same-image counterexample, from two frozen summaries."""
from html import escape
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

from control import lock
import frontier as f
from detector_frontier import derived


INK = "#122f43"
MUTE = "#4a6172"
GREEN = "#036d61"
OCHRE = "#ac471c"
BLUE = "#235b9b"
GREY = "#d5e0e4"
W,H = 1336,769


def collect():
    audit = {}
    raw = derived(audit, "D124", "compact")
    rank = derived(audit, "D125", "rank")
    task = derived(audit, "D125", "task")
    rows = []
    for ds in ("VisA","MVTec"):
        for kind in ("all","tiny"):
            old = {x["cell"]:x for x in raw if (x["dataset"],x["kind"],x["candidate"],x["reference"]) ==
                   (ds,kind,"b109_H_short","r69_mad")}
            new = {x["cell"]:x for x in rank if (x["dataset"],x["kind"]) == (ds,kind)}
            assert set(old) == set(new) == {"total","HL","LH","LL","HH"}
            for c,x in old.items():
                for a,b in [("point","actual_delta"),("lo","actual_delta_lo"),("hi","actual_delta_hi")]:
                    assert abs(float(x[a])-float(new[c][b])) < 1e-10
            total = new["total"]
            series = []
            for k in ("actual_delta","shift_delta"):
                assert int(total[k+"_valid"]) == 2000 and float(new["LL"][k]) == 0
                parts = [float(new[c][k]) for c in ("HL","LH","HH")]
                a,b,c = (float(total[k+suffix]) for suffix in ("_lo","","_hi"))
                assert a <= b <= c and abs(sum(parts)-b) < 1e-9
                series.append((a,b,c,parts))
            endpoint = "tiny_recall" if kind=="tiny" else "recall"
            t, = (x for x in task if (x["dataset"],x["branch"],x["policy"],x["endpoint"]) ==
                  (ds,"all","own",endpoint))
            counts = tuple(int(t[x]) for x in ("n","parent_alarms","actual_alarms","shift_alarms","actual_shift_disagree"))
            n,parent,actual,shift,diff=counts
            assert n>0 and abs(actual-shift)<=diff<=n and (diff+actual-shift)%2==0
            rows.append((ds,kind,series,counts))
    return rows,audit


def draw(rows):
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
           '<title id="title">Shortening the high branch changes cross-branch ordering</title>',
           '<desc id="desc">Four comparisons show the change in product-average AUROC and which image pairs drive it. A normal-only score shift gives a similar aggregate on VisA yet differs on 42 of its 506 tiny defects.</desc>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']
    put=parts.append
    def rect(x,y,w,h,c):
        put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def text(x,y,s,size=15,c=INK,strong=False,anchor="start"):
        put(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if strong else 400}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def line(x,y,x1,y1,c=GREY,w=1):
        put(f'<line x1="{x}" x2="{x1}" y1="{y}" y2="{y1}" stroke="{c}" stroke-width="{w}"/>')
    def pos(z):
        assert -6<=z<=6
        return round(448+38*z,2)
    def marker(x,y,first,c):
        if first:
            put(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{c}"/>')
        else:
            put(f'<path d="M{x} {y-7} l7 7 -7 7 -7 -7 Z" fill="{c}"/>')
    rect(0,0,W,H,"white")
    rect(0,0,W,6,GREEN)
    text(29,38,"E003    /    D124 + D125     ·     DEVELOPMENT A",14,MUTE,True)
    text(28,79,"Shortening the high branch changes cross-branch ordering",31,INK,True)
    text(29,110,"Baseline R69 uses 192 visual rows. Both interventions leave the low branch (L) unchanged.",17,MUTE)
    marker(36,143,True,GREEN)
    text(51,149,"Shorten the high branch (H) to 72 rows",16,GREEN,True)
    marker(523,143,False,BLUE)
    text(540,149,"Keep 192 rows and shift H scores by the mean change on normal calibration images",16,BLUE,True)
    rect(22,170,W-44,57,"#eff4f5")
    text(34,204,"Anomaly set",16,INK,True)
    text(448,193,"Change in macro AUROC (pp)",16,INK,True,"middle")
    for x in range(-6,7,2):
        text(pos(x),218,str(x),13,MUTE,False,"middle")
    text(734,205,"Total",15,INK,True,"middle")
    text(908,193,"Contributions (pp)",15,INK,True,"middle")
    for x,c in zip((822,908,994),("H / L","L / H","H / H")):
        text(x,217,c,14,MUTE,True,"middle")
    text(1103,193,"Detected",15,INK,True,"middle")
    text(1103,216,"images",13,MUTE,False,"middle")
    text(1241,193,"Disagree",15,INK,True,"middle")
    text(1241,216,"same images",13,MUTE,False,"middle")
    for i,(ds,kind,series,counts) in enumerate(rows):
        cy=280+i*99
        n,parent,actual,shift,diff=counts
        if i%2:
            rect(22,cy-48,W-44,97,"#f5f9fa")
        text(34,cy-6, "MVTec AD" if ds=="MVTec" else ds,18,INK,True)
        text(34,cy+18, ("Tiny" if kind=="tiny" else "All")+f"  ·  {parent}/{n} at 192",14,MUTE)
        for tick in range(-6,7,2):
            x=pos(tick)
            line(x,cy-41,x,cy+40, GREY if tick else "#72828c",1 if tick else 1.7)
        for j,((a,b,c,cells),detected) in enumerate(zip(series,(actual,shift))):
            col=GREEN if not j else BLUE
            y=cy-16+32*j
            put(f'<g><title>{ds} {kind}, {"actual" if not j else "shift"}: {b:+.3f} [{a:+.3f}, {c:+.3f}]</title>')
            line(pos(a),y,pos(c),y,col,2.4)
            for x in (pos(a),pos(c)):
                line(x,y-5,x,y+5,col,1.4)
            marker(pos(b),y,j==0,col)
            text(734,y+5,f"{b:+.2f}",16,col,True,"middle")
            for x,v in zip((822,908,994),cells):
                text(x,y+5,f"{v:+.2f}" if v else "0.00",15,OCHRE if v<0 else INK,False,"middle")
            text(1103,y+5,detected,16,col,True,"middle")
            put("</g>")
        text(1241,cy+5,f"{diff} / {n}",17,INK,True,"middle")
        line(22,cy+48,W-22,cy+48)
    for x in (777,1038,1169):
        line(x,185,x,613)
    text(29,659,"Each pair lists the anomaly branch first and the normal branch second. L / L contributes zero. Products have equal weight.",15,INK)
    text(29,686,"Whiskers are pointwise 95% intervals from 2,000 paired group resamples. Each method recalibrates its threshold on normal images.",15,MUTE)
    text(29,713,"Disagreement counts anomaly images with different decisions under the two interventions. Tiny anomalies are a subset of all anomalies.",15,MUTE)
    text(29,740,"The shift is a diagnostic. It uses the calibration differences from both model runs. No holdout result or latency claim is implied.",15,MUTE)
    put("</g></svg>")
    body="\n".join(parts)+"\n"
    ElementTree.fromstring(body)
    return body


def render(tag):
    assert tag=="D125"
    rows,audit=collect()
    file=f.BASE/"figures"/(tag+".svg")
    body=draw(rows)
    if file.exists():
        assert file.read_text()==body
    else:
        file.write_text(body)
    meta=file.with_suffix(".json")
    source=dict(command='"$PY" -B rank_plot.py '+tag,source=audit,script=f.digest(Path(__file__)),figure=f.digest(file))
    if meta.exists():
        assert json.loads(meta.read_text())==source
    else:
        meta.write_text(json.dumps(source,indent=2,sort_keys=True)+"\n")
    print(tag,len(rows),source["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        render(sys.argv[1])
