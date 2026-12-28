"""Write a dependency-free SVG from verified A6 tables, with shared axes and explicit holdout labels."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from .locks import digest
from .score_io import check

NAMES = dict(m128="MLP-128",m512="MLP-512",m1536="MLP-1536",t320="Transformer-320")
GRID = (0,24,48,96,192,288,384)
BLUE,ORANGE,DARK,MUTED,LINE = "#007580","#bc4a16","#132d42","#415d70","#ccdae1"


def table(folder,stem):
    file = folder/(stem+".csv")
    receipt = json.loads((folder/"summary.json").read_bytes())
    check(receipt["outputs"][file.name]==digest(file),"source "+stem)
    return list(csv.DictReader(file.open()))


def render(points, checks=()):
    z = ["""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="850" viewBox="0 0 1280 850"
 role="img" aria-labelledby="title desc"><title id="title">A6 · Fixed training queries and held-out checkpoint selection</title>
<desc id="desc">Four networks see either 3072 distinct objects or the first 768 four times. Lower cross-entropy is better. All panels share the same axes.</desc>
<rect width="1280" height="850" fill="#f8fafb"/><g font-family="system-ui,DejaVu Sans,sans-serif">"""]
    def text(x,y,s,size=15,col=DARK,anchor="start",bold=False):
        z.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{col}" '
                 f'font-weight="{650 if bold else 400}">{escape(str(s))}</text>')
    def path(pts,col,width=1,dash="none"):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in pts)
        z.append(f'<polyline points="{coords}" fill="none" stroke="{col}" stroke-width="{width}" '
                 f'stroke-dasharray="{dash}" stroke-linejoin="round"/>')
    text(34,43,"A6   /   Learning curves by network and data exposure",28,bold=True)
    text(35,73,"Mean three-question cross-entropy  ·  lower is better  ·  8 objects per update  ·  same first 96 updates",17,MUTED)
    for x,col,label,dash in [(35,BLUE,"3,072 distinct","none"),(247,ORANGE,"768 repeated ×4","none"),
                              (483,DARK,"Selection, 576","none"),(700,DARK,"Fixed training, 192","7 5")]:
        path([(x,104),(x+38,104)],col,3,dash)
        text(x+46,109,label)
    z.append('<circle cx="961" cy="104" r="6" fill="white" stroke="#132d42" stroke-width="2.5"/>')
    text(977,109,"Selected step")
    if checks:
        z.append('<path d="M1130,97l7,7 -7,7 -7,-7Z" fill="#132d42"/>')
        text(1143,109,"Recheck")
    for idx,(a,label) in enumerate(NAMES.items()):
        x0,y0 = 28+620*(idx%2),132+335*(idx//2)
        z.append(f'<rect x="{x0}" y="{y0}" width="604" height="323" rx="12" fill="white" stroke="#dce6eb"/>')
        text(x0+18,y0+31,label,19,bold=True)
        def xy(s,v):
            check(0<=v<=1.4,"out of range")
            return x0+53+s/384*524,y0+276-v/1.4*217
        x,y = xy(0,1.4)
        x1,y1 = xy(96,0)
        z.append(f'<rect x="{x}" y="{y}" width="{x1-x}" height="{y1-y}" fill="#eff4f7"/>')
        for v in (0,.2,.4,.6,.8,1.,1.2,1.4):
            x,y=xy(0,v)
            path([(x,y),xy(384,v)],LINE,.85)
            text(x-9,y+5,f"{v:.1f}",13,MUTED,"end")
        for s in GRID:
            x,y=xy(s,0)
            path([(x,y),(x,y+4)],MUTED)
            text(x,y+21,s,13,MUTED,"middle")
        text(x0+316,y0+315,"Optimizer update",13,MUTED,"middle")
        path([xy(96,0),xy(96,1.4)],"#889ca9",1,"3 5")
        for m,col,dx in (("original",BLUE,0),("repeat",ORANGE,182)):
            seq = sorted([r for r in points if (r["arch"],r["phase"])==(a,m)],key=lambda r:int(r["step"]))
            check(tuple(int(r["step"]) for r in seq)==GRID,"grid")
            selected, = [r for r in seq if r["selected"]=="1"]
            step = int(selected["step"])
            held = float(selected["select_ce"])
            score = [v for v in checks if v["arch"]==a and v["route"]=="all" and
                     int(v["step"])==step and v["phase"]==("shared" if step<=96 else m)]
            suffix = ""
            if checks:
                check(len(score)==1,"recheck endpoint")
                val = float(score[0]["ce"])
                suffix = f" / {val:.3f}"
                x,y = xy(step,val)
                check_point = f'<path d="M{x:.2f},{y-4:.2f}l4,4 -4,4 -4,-4Z" fill="{col}" stroke="#fff" stroke-width=".9"/>'
            text(x0+223+dx,y0+30,f"{step}  ·  {held:.3f}"+suffix,15,col,bold=True)
            for metric,dash in (("first192_ce","7 5"),("select_ce","none")):
                series = [(int(r["step"]),float(r[metric])) for r in seq]
                if m=="original":
                    path([xy(*p) for p in series[:4]],DARK,2.4,dash)
                path([xy(*p) for p in series[3:]],col,2.8,dash)
                for s,val in series:
                    if m=="repeat" and s<=96:continue
                    x,y=xy(s,val)
                    ring = s==step and metric=="select_ce"
                    c = DARK if s<=96 else col
                    z.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{5.6 if ring else 2.7}" '
                             f'fill="{"white" if ring else c}" stroke="{c}" stroke-width="{2.5 if ring else 1}">'
                             f'<title>{label} · {m} · {metric} · {s} · {val:.5f}</title></circle>')
            if checks:
                z.append(check_point)
    legend = "Panel values show selected step, selection CE" + (" / recheck CE." if checks else ".")
    text(34,829,legend+"  Shading marks the shared prefix.  Real-IAD · seen products · one seed.",15,MUTED)
    z.append("</g></svg>")
    result = "\n".join(z)+"\n"
    ET.fromstring(result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--select",type=Path,required=True)
    p.add_argument("--recheck",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.recheck:
        proof = json.loads((a.recheck/"summary.json").read_bytes())
        check(proof["choice"]==digest(a.select/"choices.json"),"recheck choice")
    svg = render(table(a.select,"selection"),table(a.recheck,"recheck") if a.recheck else [])
    with a.out.open("x") as f:
        f.write(svg)
    print(digest(a.out))


if __name__=="__main__":
    main()
