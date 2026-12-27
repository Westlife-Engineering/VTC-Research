"""Quality contrasts from the archived D120 tables. No ranking across protocols."""
import json
from html import escape
from math import ceil
from pathlib import Path
import sys
from xml.etree import ElementTree as xml

from control import lock
import frontier as f
from detector_frontier import derived


INK = "#112e42"
GREEN = "#007565"
RUST = "#b34320"
LIGHT = "#dce6e9"
GREY = "#4b6272"
BLUE = "#145c89"
ROW = 37
HEAD = 179
WIDTH = 1376
MID = (418, 727, 1039)
TINY = "tiny_recall"
R69 = "r69_mad"


def collect(tag):
    audit = {}
    pairs = derived(audit, tag, "pairs")
    wins = derived(audit, tag, "wins")
    stats = derived(audit, tag, "sensitivity")
    q = derived(audit, tag, "quality")
    den = {(d, m): f.DEN[i*3+j] for i,d in enumerate(f.DB) for j,m in enumerate(f.METRICS)}
    shared = {x["arm"]: int(x["chosen_draws"]) for x in wins if x["pool"] == "extended"}
    assert len(shared) == 16 and sum(shared.values()) == 2000
    keep = {x["pool"]: x["arm"] for x in wins if int(x["chosen"]) == 1}
    assert set(keep) == {"anchors", "extended"}
    n = {(r["dataset"], r["metric"], r["arm"]): int(r["hit"]) for r in q if r["dataset"] in f.DB}
    assert len(n) == 19*2*3
    cells = {}
    for r in pairs:
        d, m, a = r["dataset"], r["metric"], r["reference"]
        assert r["candidate"] == R69 and (d,m,a) not in cells
        p, lo, hi = (float(r[k]) for k in ("point","lo","hi"))
        assert int(r["valid"]) == 2000 and lo <= hi
        v = [p, lo, hi]
        if d in f.DB:
            delta = n[d,m,R69] - n[d,m,a]
            gains, losses = (int(r[k]) for k in ("rescued","lost"))
            assert gains-losses == (-delta if m == "fpr" else delta)
            assert abs(p - 100*delta/den[d,m]) < .00002
            v.extend([gains,losses])
        cells[d,m,a] = v
    assert len(cells) == 18*3*3
    def order(a):
        def score(m):
            return sum(n[d,m,a] * den[f.DB[1-j],m] for j,d in enumerate(f.DB))
        return (-score(TINY), score("fpr"), -score("recall"))
    # Priority is fixed by the integer comparison in D120. Below we just display its order.
    names = sorted(shared, key=order)
    assert names[0] == keep["extended"]
    names.extend((f.M, f.P))
    for a in names:
        for m in f.METRICS:
            assert abs(sum(cells[d,m,a][0] for d in f.DB)/2-cells["equal",m,a][0]) < .00002
    for r in stats:
        if r["method"] == "fixed" and r["metric"] == TINY:
            assert r["opponent"] == keep[r["pool"]]
            assert cells[r["dataset"],TINY,r["opponent"]][:3] == [float(r[k]) for k in ("point","lo","hi")]
    return audit, names, cells, shared, keep


def draw(tag):
    audit, names, cells, wins, keep = collect(tag)
    limit = max(10, ceil(max(abs(x) for a in names for d in (*f.DB,"equal")
                             for x in cells[d,TINY,a][:3])/5)*5)
    end = HEAD+ROW*len(names)+16
    groups = (*f.DB,"equal")
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{end+91}" '
             f'viewBox="0 0 {WIDTH} {end+91}" font-family="DejaVu Sans, sans-serif">',
             '<title>R69 paired differences in tiny-defect recall with two reference systems and 16 simple methods</title>']
    push = lines.append
    def box(x, y, w, h, color):
        push(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    def label(x, y, s, size=14, color=INK, bold=False, anchor="start"):
        push(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
             f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def line(x1,y1,x2,y2,c=LIGHT,t=1):
        push(f'<line x1="{x1:.1f}" y1="{y1}" x2="{x2:.1f}" y2="{y2}" stroke="{c}" stroke-width="{t}"/>')
    def locate(x,p):
        return x+95*p/limit
    box(0,0,WIDTH,end+91,"white")
    box(0,0,WIDTH,72,INK)
    label(26,32,"E003   /   R69  −  comparator     •     Tiny-defect recall",23,"white",True)
    label(26,55,"Development A    /    16 simple 192-row methods, then two reference systems    /    2,000 grouped draws with recalibration",14,"#cde2ef")
    label(WIDTH-26,31,tag,18,"white",True,"end")
    label(WIDTH-26,55,"Paired differences in percentage points",14,"#cde2ef",False,"end")
    box(0,72,WIDTH,HEAD-72,"#f1f6f8")
    label(27,108,"Comparator",16,INK,True)
    label(27,133,"Best tiny recall first",13,GREY)
    label(27,157,"Highlight = best simple method",13,GREEN)
    for i,(x,caption) in enumerate(zip(MID,("VisA   /   506 tiny","MVTec AD   /   60 tiny","Equal dataset weight"),strict=True)):
        label(x,106,caption,16,INK,True,"middle")
        for v in (-limit,0,limit):
            label(locate(x,v),156,str(v),12,GREY,False,"middle")
        if i<2:
            label(x+152,133,"R69",12,GREY,True,"middle")
            label(x+152,156,"gains / losses",12,GREY,False,"middle")
        else:
            label(x+155,133,"Net",12,GREY,True,"middle")
            label(x+155,156,"points",12,GREY,False,"middle")
    label(1300,106,"Chosen",16,INK,True,"middle")
    label(1300,133,"from 16",13,GREY,False,"middle")
    label(1300,156,"draws (%)",12,GREY,False,"middle")
    for i,a in enumerate(names):
        y=HEAD+i*ROW+16*(i>=16)
        color=("#e1f4ef" if a==keep["extended"] else "#ebf2f9" if i>=16 else "#f6f9fa" if i%2 else "white")
        box(16,y,WIDTH-32,ROW,color)
    for x in MID:
        for v in (-limit,0,limit):
            line(locate(x,v),HEAD-9,locate(x,v),end,LIGHT if v else "#8ca2ac",1 if v else 1.4)
    for x in (300,620,930,1238):
        line(x,88,x,end)
    line(16,HEAD+16*ROW+8,WIDTH-16,HEAD+16*ROW+8,"#94aeb9")
    for i,a in enumerate(names):
        y=HEAD+i*ROW+16*(i>=16)+ROW//2
        strong = a==keep["extended"]
        label(27,y+5,a,14,INK,strong)
        for d,x in zip(groups,MID,strict=True):
            point,left,right,*counts = cells[d,TINY,a]
            c = GREEN if left>0 else RUST if right<0 else BLUE
            push("<g><title>"+escape(f"{a}   {d}   {point:+.2f} [{left:+.2f}, {right:+.2f}]")+"</title>")
            line(locate(x,left),y,locate(x,right),y,c,2.6)
            for v in (left,right):
                line(locate(x,v),y-5,locate(x,v),y+5,c,1.5)
            push(f'<circle cx="{locate(x,point):.1f}" cy="{y}" r="4.8" fill="{c}"/>')
            note=f"{counts[0]} / {counts[1]}" if counts else f"{point:+.2f}"
            label(x+(152 if counts else 155),y+5,note,14,INK,strong,"middle")
            push("</g>")
        label(1300,y+5,f"{wins[a]/20:.2f}" if a in wins else "—",14,GREY,strong,"middle")
    label(27,end+26,"Right of zero favors R69. Whiskers show pointwise 95% intervals. Green lies above zero, blue includes zero, orange lies below zero.",14,GREY)
    label(27,end+49,"Gains and losses count the same images changing in either direction. The last column reselects one comparator per draw by equal-weight tiny recall.",14,GREY)
    label(27,end+72,"This view omits overall recall, false positives and timing. Development choices were already informed by these data.",14,GREY)
    push("</svg>")
    body="\n".join(lines)+"\n"
    xml.fromstring(body)
    folder=f.BASE/"figures"
    file = folder/(tag+".svg")
    if file.exists():
        assert file.read_text()==body
    else:
        file.write_text(body)
    spec=dict(command='"$PY" -B baseline_plot.py '+tag,source=audit,
              script=f.digest(Path(__file__)),figure=f.digest(file))
    meta=folder/(tag+".json")
    data=json.dumps(spec,indent=2,sort_keys=True)+"\n"
    if meta.exists():
        assert meta.read_text()==data
    else:
        meta.write_text(data)
    print(tag,keep,spec["figure"])


if __name__ == "__main__":
    with lock("timing", shared=True):
        draw(sys.argv[1])
