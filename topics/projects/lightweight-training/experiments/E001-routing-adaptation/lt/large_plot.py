"""DScale5 training anchor, checkpoint selection and real answers from one frozen selection."""
import argparse
from html import escape
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from .dispatch import read
from .fit_plot import table,NAMES,DARK,BLUE,ORANGE,MUTED,LINE
from .locks import digest
from .score_io import check

NETS=("m512","t320")
STEPS=(672,768,864,960,1056,1152)
ARMS={"replay":("Replay original photos","#69549b"),
      "camera":("Change camera",BLUE),"newnormal":("Change camera + new normal objects",ORANGE)}


def prepare(training,metrics,decisions):
    want={(a,m,t) for a in NETS for t in STEPS for m in (("new",) if t==672 else ARMS)}
    indexed=[]
    for data,cohort,n in ((training,"fixed192",192),(metrics,"a6_select",576)):
        out={}
        for r in data:
            key=r["arch"],r["mode"],int(r["step"])
            check(key not in out and r["cohort"]==cohort and r["route"]=="all" and
                  int(r["n"])==n and int(r["visible"])==n//2,"panel or duplicate")
            ce=float(r["ce"])
            k=int(r["visible_singles"])
            check(math.isfinite(ce) and ce>=0 and 0<=k<=n//2,"wrong units")
            out[key]=(ce,k)
        check(set(out)==want,"checkpoint coverage")
        indexed.append(out)
    series,selected={},{}
    for a in NETS:
        for m in ARMS:
            keys=[(a,"new" if t==672 else m,t) for t in STEPS]
            series[a,m]=[(indexed[0][k][0],*indexed[1][k]) for k in keys]
            best=min(range(len(keys)),key=lambda j:series[a,m][j][1])
            selected[a,m]=STEPS[best]
    check(len(decisions)==len(selected) and
          {(r["arch"],r["mode"],int(r["step"])) for r in decisions}==
          {(a,m,t) for (a,m),t in selected.items()},"selection mismatch")
    return series,selected


def render(data,picks):
    z=['<svg xmlns="http://www.w3.org/2000/svg" width="1410" height="727" viewBox="0 0 1410 727" '
       'role="img" aria-labelledby="title desc"><title id="title">DScale5 learning curves</title>'
       '<desc id="desc">One training probe and two checkpoint selection metrics by network. '
       'Only the centre column determines the selected checkpoint.</desc>'
       '<rect width="100%" height="100%" fill="#f7f9fb"/><g font-family="DejaVu Sans,sans-serif">']
    def txt(x,y,v,size=14,col=DARK,anchor="start",bold=False):
        z.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{anchor}" '
                 f'font-weight="{700 if bold else 400}">{escape(str(v))}</text>')
    def line(x,y,a,b,c=LINE,w=1):
        z.append(f'<path d="M{x:.2f} {y:.2f}L{a:.2f} {b:.2f}" stroke="{c}" stroke-width="{w}"/>')
    txt(23,36,"More views or more objects at the same training budget?",26,bold=True)
    txt(23,63,"DScale5    /    8 objects and 24 answers per update    /    Shared state at 672 updates    /    One seed",16,MUTED)
    for x,(label,col) in zip((26,366,628),ARMS.values()):
        line(x,91,x+31,91,col,3)
        txt(x+41,96,label,16,col)
    txt(1380,96,"X axis   •   cumulative updates",14,MUTED,"end")
    for j,title in enumerate(("Training CE · fixed 192","Selection CE · 576","All three correct · visible 288")):
        vals=[triplet[j] for seq in data.values() for triplet in seq]
        spread=max(vals)-min(vals)
        ticks=(5,10,15,20,25,40,50,80,100) if j==2 else (.01,.02,.03,.04,.05,.08,.1,.15,.2,.25,.5,1,2)
        step=next(q for q in ticks if q*5>=spread)
        lo=step*(math.floor(min(vals)/step)-.35)
        hi=step*(math.ceil(max(vals)/step)+.35)
        if hi-lo<2*step:
            lo-=step
            hi+=step
        for i,a in enumerate(NETS):
            root,y=16+466*j,114+251*i
            z.append(f'<rect x="{root}" y="{y}" width="450" height="238" fill="white" stroke="{LINE}" rx="8"/>')
            txt(root+13,y+26,NAMES[a],15,DARK,bold=True)
            txt(root+436,y+26,title,14,MUTED,"end")
            def tx(t):
                return root+59+(t-STEPS[0])*359/(STEPS[-1]-STEPS[0])
            def ty(t):
                return y+43+(hi-t)*153/(hi-lo)
            for k in range(math.ceil(lo/step),math.floor(hi/step)+1):
                b=ty(k*step)
                line(tx(672),b,tx(1152),b)
                txt(root+48,round(b+4,2),f"{k*step:.0f}" if j==2 else f"{k*step:.2f}",13,MUTED,"end")
            for t in STEPS:
                txt(round(tx(t),2),y+222,t,13,MUTED,"middle")
            for idx,(mode,(label,col)) in enumerate(ARMS.items()):
                pts=[(tx(t),ty(v[j])) for t,v in zip(STEPS,data[a,mode])]
                points=" ".join(f"{x:.2f},{v:.2f}" for x,v in pts)
                z.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round"/>')
                for t,(x,b),p in zip(STEPS,pts,data[a,mode]):
                    if t==672 and idx>0:
                        continue
                    c=DARK if t==672 else col
                    z.append(f'<circle cx="{x:.2f}" cy="{b:.2f}" r="3.7" fill="{c}"><title>'
                             f'{a}   {"Shared" if t==672 else label}   {t}   {p[j]:.4g}</title></circle>')
            if j==1:
                for idx,(mode,(_,col)) in enumerate(ARMS.items()):
                    t=picks[a,mode]
                    b=ty(data[a,mode][STEPS.index(t)][j])
                    z.append(f'<circle cx="{tx(t):.2f}" cy="{b:.2f}" r="{7+idx*1.9}" fill="none" stroke="{col}" stroke-width="1.5"/>')
    txt(23,639,"Rings mark the minimum selection CE for each path. The right panel uses the same selection objects and is descriptive.",15,MUTED)
    txt(23,666,"At 1,152 updates each path has seen 9,216 object exposures. The paths cover 5,376 / 5,376 / 6,336 unique objects in legend order.",15,MUTED)
    txt(23,693,"All paths retain 64 query and 16 reference visual tokens. Lower CE and higher answer counts are better. Recheck objects are excluded.",15,MUTED)
    z.append("</g></svg>")
    body="\n".join(z)
    ET.fromstring(body)
    return body


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    src=args.select/"summary.json"
    check(digest(src)==args.sha256 and read(src)["stage"]=="select","not DScale5 selection")
    data=prepare(*(table(args.select,k) for k in ("training","metrics","decisions")))
    with args.out.open("x") as f:
        f.write(render(*data))
    print(digest(args.out))


if __name__=="__main__":
    main()
