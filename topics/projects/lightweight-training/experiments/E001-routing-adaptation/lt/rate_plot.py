"""Render A7 frozen-selection trajectories, with optional independent recheck labels."""
import argparse
from html import escape
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from .fit_plot import DARK, MUTED, LINE, NAMES, table
from .locks import digest
from .score_io import check

STEPS = (96,192,384)
COLORS = {"slow":"#647481","base":"#b04819","fast":"#007280"}
LABEL = {"slow":"5e-5","base":"1e-4","fast":"2e-4"}


def index(rows):
    values = {(r["arch"],r["mode"],int(r["step"])):r for r in rows}
    check(len(values)==len(rows),"duplicate result")
    return values


def render(source, check_dir=None):
    sets = [index(table(source,file)) for file in ("training","metrics")]
    chosen = {r["arch"]:(r["mode"],int(r["step"])) for r in table(source,"decisions") if r["policy"]=="nine"}
    keys = {(a,m,t) for a in NAMES for m in COLORS for t in STEPS}
    check(sets[0].keys()==sets[1].keys()==keys and set(chosen)==set(NAMES),"A7 grid")
    extra = None
    if check_dir:
        check(json.loads((check_dir/"summary.json").read_bytes())["choice"]==digest(source/"rate_choices.json"),
              "recheck receipt")
        extra = index(table(check_dir,"metrics"))
    z = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="794" viewBox="0 0 1240 794" '
         'role="img" aria-labelledby="title desc"><title id="title">A7 learning rates</title>'
         '<desc id="desc">Each column uses one adapter. Three learning rates, three checkpoint steps. '
         'Training loss and selection loss decrease at different rates.</desc>'
         '<rect width="1240" height="794" fill="#fff"/><g font-family="DejaVu Sans,sans-serif">']
    def text(x,y,v,size=15,col=DARK,anchor="start",bold=False):
        z.append(f'<text x="{x}" y="{y}" fill="{col}" text-anchor="{anchor}" font-size="{size}" '
                 f'font-weight="{700 if bold else 400}">{escape(str(v))}</text>')
    def line(x,y,right,bottom,col=LINE,width=1):
        z.append(f'<path d="M{x:.2f} {y:.2f}L{right:.2f} {bottom:.2f}" stroke="{col}" stroke-width="{width}"/>')
    text(28,41,"A7   /   Learning rate and checkpoint choice",27,bold=True)
    text(28,73,"3,072 distinct objects   ·   8 per update   ·   same image, support and question order",16,MUTED)
    for i,m in enumerate(COLORS):
        x = 850+i*120
        line(x,35,x+27,35,COLORS[m],4)
        text(x+37,40,LABEL[m],16,COLORS[m],bold=True)
    text(850,73,"Ring marks selection by mean CE",16,MUTED)
    panels = (
        ("Fixed train","192 objects","CE ↓",0,"ce",(.8,.9,1.,1.1,1.2)),
        ("Selection","576 objects","CE ↓",1,"ce",(.9,1.,1.1,1.2)),
        ("All 3 right","288 visible","Objects ↑",1,"visible_singles",(20,40,60,80,100)),
    )
    for i,a in enumerate(NAMES):
        x = 194+i*258
        m,t = chosen[a]
        text(x+103,116,NAMES[a],19,DARK,"middle",True)
        for j,(label,n,metric,cohort,k,ticks) in enumerate(panels):
            y = 137+j*168
            if not i:
                text(24,y+40,label,17,bold=True)
                text(24,y+65,n,14,MUTED)
                text(24,y+90,metric,14,MUTED)
            def xy(step,v):
                check(ticks[0]<=v<=ticks[-1],"limits")
                return x+4+(step-96)*198/288,y+137-(v-ticks[0])*131/(ticks[-1]-ticks[0])
            for tick in ticks:
                yy = xy(96,tick)[1]
                line(x,yy,x+207,yy)
                text(x-8,yy+4,f"{tick:.1f}" if k=="ce" else tick,13,MUTED,"end")
            for mode,col in COLORS.items():
                pts = []
                for step in STEPS:
                    value = float(sets[cohort][a,mode,step][k])
                    xx,yy = xy(step,value)
                    if pts:
                        line(*pts[-1],xx,yy,col,2.4)
                    pts.append((xx,yy))
                    ring = (mode,step)==(m,t)
                    z.append(f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="{5 if ring else 3}" '
                             f'fill="{"white" if ring else col}" stroke="{col}" stroke-width="2">'
                             f'<title>{a} {label} {LABEL[mode]} {step} · {value:.4f}</title></circle>')
            if j==2:
                for step in STEPS:
                    text(xy(step,20)[0],y+159,step,13,MUTED,"middle")
        text(x+103,670,f"{LABEL[m]}   /   {t} updates",16,COLORS[m],"middle",True)
        loss = float(sets[1][a,m,t]["ce"])
        value = f"{loss:.4f}"
        if extra:
            value+=f'   →   {float(extra[a,m,t]["ce"]):.4f}'
        text(x+103,703,value,17,DARK,"middle")
    text(24,670,"Selected",15,bold=True)
    text(24,703,"CE" if not extra else "CE → recheck",15,bold=True)
    line(24,724,1212,724)
    text(24,751,"One seed. Top two scales differ. All curves use frozen checkpoints. Triple accuracy uses actual first symbols.",15,MUTED)
    text(24,775,"Recheck uses 576 separate objects. Curves use training and selection objects only." if extra else
         "All shown choices use the 576 selection objects. Independent recheck is separate.",15,MUTED)
    z.append("</g></svg>")
    raw = "\n".join(z)+"\n"
    ET.fromstring(raw)
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select",type=Path,required=True)
    p.add_argument("--recheck",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    raw = render(a.select,a.recheck)
    with a.out.open("x") as f:
        f.write(raw)
    print(digest(a.out))


if __name__=="__main__":
    main()
