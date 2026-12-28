"""Show the paired change in the route gap under a smaller query budget (DScale6b)."""
import argparse
from html import escape
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from .dispatch import read
from .fit_plot import table, NAMES, DARK, BLUE, ORANGE, LINE, MUTED
from .locks import digest
from .score_io import check

NETS=("m512","t320")
MODES={"base":"Original", "dscale3_replay":"Replay", "dscale3_camera":"Other camera",
       "dscale3_new":"New objects", "dscale4_route_plus":"Forward cycle",
       "dscale4_route_minus":"Reverse cycle","dscale4_support2":"New reference",
       "dscale4_options":"Shuffle options", "dscale5_replay":"Replay",
       "dscale5_camera":"Other camera","dscale5_newnormal":"Also new normals"}
STEPS={m:384 if m=="base" else 1152 if m.startswith("dscale5") else 672 for m in MODES}


def points(effects,transitions,modes):
    data={}
    for r in effects:
        if (r["panel"],r["metric"],r["subset"],r["control"],r["effect"])!=(
           "pooled","singles","visible","","shift"):
            continue
        a,m=r["arch"],r["mode"]
        check((a,m) not in data and m in modes,"repeated or unknown endpoint")
        check(int(r["step"])==STEPS[m] and (r["n"],r["products"],r["draws"])==("192","24","2000"),
              "conditions")
        delta,lo,hi=(100*float(r[k]) for k in ("delta","lo","hi"))
        check(all(math.isfinite(v) for v in (delta,lo,hi)) and lo<=hi and
              abs(delta-100*int(r["net"])/192)<1e-8,"inconsistent change")
        data[a,m]=(delta,lo,hi)
    paired={}
    for r in transitions:
        if (r["panel"],r["metric"],r["subset"])!=("pooled","singles","visible"):
            continue
        key=r["arch"],r["mode"]
        check(key in data and key not in paired and int(r["step"])==STEPS[key[1]] and r["n"]=="192",
              "wrong transition")
        ns=tuple(int(r[route+"_"+k]) for route in ("wide","div") for k in ("64","16"))
        w,u,d,v=ns
        check(all(0<=x<=192 for x in ns) and
              abs(100*(u-w-v+d)/192-data[key][0])<1e-8,"unpaired counts")
        paired[key]=ns+data[key]
    check(set(data)==set(paired)=={(a,m) for a in NETS for m in modes},"missing endpoint")
    return paired


def render(data):
    modes=[m for m in MODES if ("m512",m) in data]
    height=260+len(modes)*43
    width=1350
    z=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
       f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">'
       '<title id="title">DScale6b. Visible defects with all three questions correct</title>'
       '<desc id="desc">Tables show hits with 64 and 16 query visual tokens, paired on 192 objects. '
       'Whiskers show uncertainty in the change in the gap between routes.</desc>'
       f'<rect width="100%" height="100%" fill="white"/><g font-family="DejaVu Sans,sans-serif">']
    def text(x,y,msg,size=14,col=DARK,align="start",bold=False):
        z.append(f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}" fill="{col}" '
                 f'font-size="{size}" text-anchor="{align}">{escape(str(msg))}</text>')
    def line(x,y,u,v,col=LINE,weight=1):
        z.append(f'<path d="M{x:.2f} {y}L{u:.2f} {v}" stroke="{col}" stroke-width="{weight}"/>')
    text(24,37,"When the query budget falls from 64 to 16 visual tokens",26,bold=True)
    text(24,65,"DScale6b    /    All three answers correct on the same 192 visible defects    /    Positive changes favour wide relative to DIV",16,MUTED)
    lo=min(-5,5*math.floor(min(p[5] for p in data.values())/5))
    hi=max(5,5*math.ceil(max(p[6] for p in data.values())/5))
    top=142
    text(25,126,"Steps",13,MUTED)
    text(92,126,"Training data",13,MUTED)
    for i,m in enumerate(modes):
        y=top+43*i
        t=STEPS[m]
        if i%2==0:
            z.append(f'<rect x="15" y="{y}" width="1320" height="43" fill="#f2f7f8"/>')
        if not i or t!=STEPS[modes[i-1]]:
            line(15,y,1335,y,MUTED)
            text(25,y+27,f"{t:,}",15,DARK,bold=True)
        text(92,y+27,MODES[m],15,DARK,bold=m=="base" or m.endswith("_replay"))
    bottom=top+43*len(modes)
    line(15,bottom,1335,bottom)
    for j,a in enumerate(NETS):
        x=265+536*j
        text(x+263,98,NAMES[a],20,DARK,"middle",True)
        text(x+58,126,"wide  64 → 16",13,MUTED,"middle")
        text(x+173,126,"DIV  64 → 16",13,MUTED,"middle")
        text(x+367,126,"Change in wide − DIV  (pp)",13,MUTED,"middle")
        line(x,109,x,bottom)
        def px(t):
            return x+248+(t-lo)*215/(hi-lo)
        for q in range(lo,hi+1,5):
            line(px(q),top,px(q),bottom,MUTED if q==0 else LINE,1.5 if q==0 else 1)
            text(px(q),bottom+19,q,12,MUTED,"middle")
        for i,m in enumerate(modes):
            y=top+43*i+22
            w,u,d,v,p,l,h=data[a,m]
            text(x+58,y+5,f"{w} → {u}",15,DARK,"middle")
            text(x+173,y+5,f"{d} → {v}",15,DARK,"middle")
            col=BLUE if p>0 else ORANGE if p<0 else DARK
            line(px(l),y,px(h),y,col,2.4)
            for q in (l,h):
                line(px(q),y-4,px(q),y+4,col,1.6)
            z.append(f'<circle cx="{px(p):.2f}" cy="{y}" r="5" stroke="{col}" stroke-width="2" '
                     f'fill="{col if l*h>0 else "white"}"><title>{MODES[m]}   {p:+.2f} [{l:+.2f}, {h:+.2f}] pp</title></circle>')
            text(x+524,y+5,f"{p:+.1f}",15,col,"end",True)
    text(25,bottom+53,"Dots show the gap at 16 minus the gap at 64. Whiskers show 95% intervals from 2,000 paired product resamples.",15,MUTED)
    text(25,bottom+79,"Open dots include zero. All runs use 16 reference visual tokens, one training seed and reused dev1 + dev2 objects.",15,MUTED)
    text(25,bottom+104,"672 steps branch from Original. 1,152 steps branch from New objects at 672. Compare each strategy with Replay at the same step.",15,MUTED)
    z.append("</g></svg>")
    text_out="\n".join(z)
    ET.fromstring(text_out)
    return text_out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d6b",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    source=args.d6b/"summary.json"
    check(digest(source)==args.sha256 and read(source)["part"] is None,"complete DScale6b required")
    data=points(table(args.d6b,"effects"),table(args.d6b,"transitions"),MODES)
    with args.out.open("x") as f:
        f.write(render(data))
    print(digest(args.out))


if __name__=="__main__":
    main()
