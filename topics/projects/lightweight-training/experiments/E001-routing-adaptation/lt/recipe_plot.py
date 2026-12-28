"""Plot equal-step paired routing gaps for A11 from the audited aggregate table."""
import argparse
from html import escape
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from .fit_plot import NAMES, BLUE, ORANGE, DARK, MUTED, LINE, table
from .locks import digest
from .score_io import check

MODES = {"slow":"5e-5 constant", "base":"1e-4 constant", "fast":"2e-4 constant",
         "tail_cosine":"Late decay", "warm_constant":"Warm + flat", "warm_cosine":"Warm + cosine"}
NETS = ("m512","t320")


def subset(rows):
    out={}
    for r in rows:
        if (r["panel"],r["metric"],r["subset"],r["effect"],r["reference"]) != (
                "pooled","singles","visible","gap","") or r["policy"] not in MODES:
            continue
        check(r["policy"]==r["mode"] and (r["n"],r["step"],r["products"],r["draws"])==
              ("192","384","24","2000"),"protocol mismatch")
        k=r["arch"],int(r["k"]),r["policy"]
        vals=tuple(100*float(r[n]) for n in ("delta","lo","hi"))
        before,after=(round(192*float(r[n])) for n in ("before","after"))
        check(k not in out and all(math.isfinite(x) for x in vals) and
              abs(192*vals[0]-100*(after-before))<1e-5 and vals[1]<=vals[2],"bad point")
        out[k]=(before,after,*vals)
    check(set(out)=={(a,b,m) for a in NETS for b in (16,64) for m in MODES},"coverage")
    return out


def render(data):
    z=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="776" viewBox="0 0 1280 776" '
       'role="img" aria-labelledby="title desc"><title id="title">A11 routing after training</title>'
       '<desc id="desc">Paired differences in actual all-three accuracy among visible defects. '
       'Each panel uses the same scale. Positive values favour wide.</desc>'
       '<rect width="1280" height="776" fill="#f7fafb"/><g font-family="DejaVu Sans,sans-serif">']
    def text(x,y,msg,size=15,colour=DARK,anchor="start",bold=False):
        z.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                 f'fill="{colour}" font-weight="{700 if bold else 400}">{escape(str(msg))}</text>')
    def line(x,y,u,v,col=LINE,w=1):
        z.append(f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{col}" stroke-width="{w}"/>')
    text(25,35,"A11 / How training changes the routing gap",26,DARK,bold=True)
    text(25,63,"All three answers correct on 192 visible defects   •   384 updates per recipe   •   Same weights for both routes",16,MUTED)
    ticks=[v for p in data.values() for v in p[2:]]
    lo,hi=min(-5,5*math.floor(min(ticks)/5)),max(5,5*math.ceil(max(ticks)/5))
    for col,arch in enumerate(NETS):
        for row,budget in enumerate((16,64)):
            x,y=18+col*629,83+row*301
            z.append(f'<rect x="{x}" y="{y}" width="614" height="290" rx="7" stroke="{LINE}" fill="white"/>')
            text(x+15,y+26,f"{NAMES[arch]}   /   {budget} query visual tokens",18,DARK,bold=True)
            text(x+15,y+51,"Recipe",13,MUTED)
            text(x+192,y+51,"DIV",13,MUTED,"middle")
            text(x+245,y+51,"wide",13,MUTED,"middle")
            text(x+395,y+51,"wide − DIV  (pp)",13,MUTED,"middle")
            text(x+594,y+51,"Gap",13,MUTED,"end")
            def px(t):
                return x+285+245*(t-lo)/(hi-lo)
            line(x+12,y+60,x+602,y+60)
            for tick in range(lo,hi+1,5):
                line(px(tick),y+63,px(tick),y+262,MUTED if not tick else LINE,1.6 if not tick else 1)
                text(px(tick),y+280,f"{tick:g}",12,MUTED,"middle")
            for j,(mode,label) in enumerate(MODES.items()):
                ypos=y+78+j*33
                div,wide,gap,l,h=data[arch,budget,mode]
                bold=mode=="base"
                text(x+15,ypos+5,label,15,DARK,bold=bold)
                text(x+192,ypos+5,div,15,DARK,"middle",bold)
                text(x+245,ypos+5,wide,15,DARK,"middle",bold)
                colour=BLUE if gap>0 else ORANGE if gap<0 else DARK
                line(px(l),ypos,px(h),ypos,colour,2.5)
                for v in (l,h):
                    line(px(v),ypos-4,px(v),ypos+4,colour,1.6)
                z.append(f'<circle cx="{px(gap):.2f}" cy="{ypos}" r="5" stroke="{colour}" stroke-width="2" '
                         f'fill="{colour if l*h>0 else "white"}"><title>{label}: {gap:.2f} [{l:.2f}, {h:.2f}] pp</title></circle>')
                text(x+594,ypos+5,f"{gap:+.1f}",15,colour,"end",True)
    text(25,708,"Whiskers show 95% paired intervals from 2,000 product resamples. Open circles mark intervals containing zero.",15,MUTED)
    text(25,733,"Decay and warmup use peak 1e-4. Late decay starts after 288 updates. Warmup lasts 16 updates. Reference budget is 16.",15,MUTED)
    text(25,758,"Counts use actual first-symbol answers on dev1 + dev2. One training seed. Uncertainty in changes between recipes is separate.",15,MUTED)
    z.append("</g></svg>")
    body="\n".join(z)
    ET.fromstring(body)
    return body


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a11",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    text=render(subset(table(a.a11,"effects")))
    with a.out.open("x") as f:
        f.write(text)
    print(digest(a.out))


if __name__=="__main__":
    main()
