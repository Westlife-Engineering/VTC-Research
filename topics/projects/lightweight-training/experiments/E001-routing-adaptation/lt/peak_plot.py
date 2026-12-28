"""A12. Display all 36 validated checkpoints without inspecting recheck results."""
import argparse
import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from .locks import digest
from .score_io import check

NETS = ("m512", "t320")
SCHEDULES = ("constant", "warm_cosine")
RATES = {"slow":5e-5, "base":1e-4, "fast":2e-4}
STEPS = (96, 192, 384)
COLUMNS = tuple((a, s) for a in NETS for s in SCHEDULES)
ROWS = (
    ("Training CE", "192 fixed training objects", .84, 1.14, "low"),
    ("Selection CE", "576 held-out objects", .84, 1.14, "low"),
    ("All three correct", "288 visible defects", 25, 80, "high"),
    ("Detected", "288 visible defects", 180, 235, "high"),
    ("False alarms", "144 normal objects", 20, 80, "warn"),
    ("False alarms", "144 hidden defects", 20, 80, "warn"),
)


def validate(training, metrics, grid):
    keys = {(a,s,m,t) for a,s in COLUMNS for m in RATES for t in STEPS}
    def indexed(rows, cohort=None):
        table = {}
        for r in rows:
            k = r["arch"], r["schedule"], r["mode"], int(r["step"])
            check(k in keys and k not in table, "key")
            if cohort!="fixed192" or "lr" in r:
                check(float(r["lr"]) == RATES[k[2]], "wrong peak")
            if cohort:
                check(r["cohort"] == cohort and r["route"] == "all", "panel")
                n, pos, normal, inv = (int(r[q]) for q in ("n","visible","normal","invisible"))
                check(n == (192 if cohort == "fixed192" else 576) and n == pos+normal+inv, "size")
                if cohort == "a6_select":
                    check((pos,normal,inv) == (288,144,144), "class counts")
                    check(0 <= int(r["visible_singles"]) <= int(r["visible_vis_alarm"]) <= pos
                          and 0 <= int(r["normal_vis_alarm"]) <= normal
                          and 0 <= int(r["invisible_vis_alarm"]) <= inv, "answer counts")
            check(0 < float(r["ce"]) < math.inf, "loss")
            table[k] = r
        check(set(table)==keys, "incomplete selection")
        return table
    tr, val, g = indexed(training,"fixed192"), indexed(metrics,"a6_select"), indexed(grid)
    selected = set()
    for a,s in COLUMNS:
        group = [k for k in keys if k[:2] == (a,s)]
        picks = [k for k in group if int(g[k]["selected"])]
        check(len(picks)==1 and picks[0]==min(group, key=lambda k:(
            float(val[k]["ce"]), k[3], ("base","slow","fast").index(k[2]))), "wrong choice")
        selected.update(picks)
    cells = {}
    for k in keys:
        check(abs(float(val[k]["ce"])-float(g[k]["ce"])) < 1e-10, "selection CE mismatch")
        cells[k] = (float(tr[k]["ce"]),float(val[k]["ce"]),
                    *(int(val[k][f]) for f in ("visible_singles","visible_vis_alarm",
                                                "normal_vis_alarm","invisible_vis_alarm")))
        for x, (_,_,lo,hi,_) in zip(cells[k],ROWS,strict=True):
            check(lo<=x<=hi, "range outside published scale")
    return cells, selected


def color(x, lo, hi, style):
    z = (x-lo)/(hi-lo)
    z = 1-z if style=="low" else z
    start = (252,247,240) if style=="warn" else (243,248,250)
    end = (158,53,25) if style=="warn" else (0,91,96)
    channels = [round(a*(1-z)+b*z) for a,b in zip(start,end)]
    return "#%02x%02x%02x"%tuple(channels), ("white" if z>=.67 else "#092331")


def render(cells, selected):
    root = ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","width":"1300","height":"1110",
                              "viewBox":"0 0 1300 1110","role":"img","aria-labelledby":"title desc"})
    ET.SubElement(root,"title",id="title").text = "A12. Learning rate, training duration and schedule"
    ET.SubElement(root,"desc",id="desc").text = (
        "Thirty-six checkpoints scored on the same questions. Each group has three learning rates "
        "and three training durations. A box marks the lowest selection loss in each group.")
    layer = ET.SubElement(root,"g",{"font-family":"DejaVu Sans, sans-serif"})
    ink, muted = "#102c40", "#466072"
    def add(tag,**kw):
        return ET.SubElement(layer,tag,{k.replace("_","-"):str(v) for k,v in kw.items()})
    def text(x,y,s,size=16,col=ink,mid=False,bold=False):
        add("text",x=x,y=y,font_size=size,fill=col,text_anchor="middle" if mid else "start",
            font_weight="bold" if bold else "normal").text=str(s)
    add("rect",width=1300,height=1110,fill="white")
    text(34,36,"A12    /    REAL-IAD     •     64 QUERY AND 16 REFERENCE VISUAL TOKENS",14,muted,bold=True)
    text(34,78,"How learning rate and duration affect loss and answers",32,bold=True)
    text(34,114,"Darker teal shows lower loss or more correct answers. Darker rust shows more false alarms.",18,muted)
    text(34,161,"MEASURE",15,muted,bold=True)
    text(257,161,"PEAK",15,muted,True,True)
    text(257,188,"× 10⁻⁵",15,muted,True)
    for i,name in enumerate(("MLP-512","Transformer-320")):
        text(545+i*482,157,name,21,ink,True,True)
    for i,(a,s) in enumerate(COLUMNS):
        x=312+241*i
        text(x+108,187,("Constant" if s=="constant" else "Warmup + cosine"),17,ink,True)
        for j,t in enumerate(STEPS):
            text(x+36+72*j,217,str(t),16,muted,True,True)
    for q,(name,denom,lo,hi,style) in enumerate(ROWS):
        y=232+132*q
        add("line",x1=30,y1=y-6,x2=1255,y2=y-6,stroke="#d4dee5")
        text(34,y+40,name,18,ink,False,True)
        text(34,y+65,denom,14,muted)
        text(34,y+88,f"{lo:g} – {hi:g}",14,muted)
        for p,m in enumerate(RATES):
            top=y+36*p
            text(257,top+23,round(RATES[m]*1e5),16,muted,True)
            for i,(a,s) in enumerate(COLUMNS):
                for j,t in enumerate(STEPS):
                    k=a,s,m,t
                    val=cells[k][q]
                    x=312+241*i+72*j
                    bg,fg=color(val,lo,hi,style)
                    pick=k in selected and q==1
                    add("rect",x=x+1,y=top+1,width=70,height=34,rx=3,fill=bg,
                        stroke=("#092331" if pick else "none"),stroke_width=3)
                    text(x+36,top+23,f"{val:.3f}" if q<2 else str(val),16,fg,True,pick)
    text(34,1047,"Columns give training steps. The outline marks each schedule’s lowest selection CE.",17,ink)
    text(34,1077,"One seed. Each object has one route and three questions. Counts use the model’s first answer symbol.",16,muted)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)+b"\n"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--select",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    src=a.select/"summary.json"
    check(digest(src)==a.sha256,"selection receipt")
    meta=json.loads(src.read_bytes())
    check(meta["stage"]=="select","selection only")
    def table(name):
        path=a.select/(name+".csv")
        check(digest(path)==meta["outputs"][path.name],"source "+name)
        with path.open() as f:
            return list(csv.DictReader(f))
    data=render(*validate(*(table(n) for n in ("training","metrics","grid"))))
    ET.fromstring(data)
    with a.out.open("xb") as f:
        f.write(data)
    print(a.out,digest(a.out))


if __name__=="__main__":
    main()
