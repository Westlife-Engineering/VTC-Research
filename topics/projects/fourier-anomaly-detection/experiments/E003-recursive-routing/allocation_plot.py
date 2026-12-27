"""D141. Put normal-set instability beside the realized gain of a larger library."""
from html import escape
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

from control import lock
from detector_frontier import derived
import frontier as f

DATASETS = {"VisA":"VisA","MVTec":"MVTec AD"}
NAVY, MUTED, DARK, LINE = "#132f47", "#425c73", "#254865", "#c9d9e4"
TEAL, RED, BLUE, LIGHT = "#087365", "#ac4216", "#386bb5", "#eaf2f9"
W,H = 1350,900


def collect():
    audit={}
    items,plans,bound,pairs=[derived(audit,"D141",k) for k in ("products","plans","capacity","pairs")]
    out=[]
    for ds,title in DATASETS.items():
        rows=sorted([v for v in items if v["dataset"]==ds],
                    key=lambda v:(-float(v["discordance"]),v["product"]))
        counts=[r for r in bound if r["dataset"]==ds and r["rule"]=="guard" and int(r["feasible"])]
        minimum=min(counts,key=lambda r:int(r["min_resident"]))
        policies={z["rule"]:z for z in plans if z["dataset"]==ds}
        required=int(minimum["r_products"])
        assert int(minimum["min_resident"])==int(policies["guard"]["resident"])
        assert required==min(int(r["r_products"]) for r in counts)
        half=len(rows)//2
        high={r["product"] for r in rows[:half]}
        low={r["product"] for r in rows[-half:]}
        assert high==set(json.loads(policies["unstable"]["rich"]))
        assert low==set(json.loads(policies["reverse"]["rich"]))
        point,=[r for r in pairs if r["dataset"]==ds and r["rule"]=="unstable"
                and r["reference"]=="reverse" and r["metric"]=="net_correct"]
        values=[]
        for v in rows:
            x=int(v["r_tp"])-int(v["r_fp"])-int(v["x_tp"])+int(v["x_fp"])
            n=int(v["positive"])+int(v["normal"])
            assert abs(x)<=14 and n>0 and 0<=float(v["discordance"])<=.22
            values.append((v["product"],n,float(v["discordance"])*100,x))
        gap=sum(v[-1] for v in values[:half])-sum(v[-1] for v in values[-half:])
        assert gap==float(point["point"]) and int(point["valid"])==2000
        out.append((title,values,minimum,policies,tuple(float(point[k]) for k in ("point","lo","hi"))))
    assert sum(len(x[1]) for x in out)==27
    return out,audit


def draw(out):
    body=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="h d">',
          '<title id="h">Do unstable normal scores identify where R69 helps?</title>',
          '<desc id="d">All 27 products sorted within dataset by normal rank disagreements. '
          'Blue rows receive R69. The last column gives the net change in correct decisions '
          'versus ag16. VisA favors the proposed assignment. MVTec AD does not.</desc>',
          '<g font-family="DejaVu Sans, Arial, sans-serif">']
    put=body.append
    def text(x,y,value,size=15,c=NAVY,b=False,anchor="start"):
        put(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}" '
            f'font-weight="{700 if b else 400}">{escape(str(value))}</text>')
    def rect(x,y,w,h,c):
        put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    rect(0,0,W,H,"white")
    text(35,33,"E003   /   D141      •      FIXED 192 VISUAL ROWS      /      DEVELOPMENT A",14,MUTED,True)
    text(35,77,"Where is the larger normal library worth keeping?",32,NAVY,True)
    text(35,109,"Rank products by how often two ag16 reference sets disagree on the order of normal images. Give R69 to the top half, rounded down.",17)
    rect(36,132,19,13,BLUE)
    text(66,144,"Assigned R69",15,DARK)
    text(260,144,"Gain = additional correct decisions with R69 vs ag16 on all development images in that product.",15,MUTED)
    for i,(title,rows,minimum,plans,(gap,lo,hi)) in enumerate(out):
        left=35+655*i
        half=len(rows)//2
        text(left,195,title,24,NAVY,True)
        text(left+620,194,f"{half} of {len(rows)} products assigned R69",15,DARK,False,"end")
        rect(left,213,620,1,LINE)
        for x,label,align in ((12,"Product","start"),(192,"Images","end"),(213,"Normal discordance","start"),(442,"Gain in images","start")):
            text(left+x,240,label,14,MUTED,True,align)
        rect(left,252,620,30*half,LIGHT)
        rect(left,252,4,30*half,BLUE)
        for j,(product,n,rate,delta) in enumerate(rows):
            y=267+30*j
            text(left+12,y+5,product,15,NAVY,j<half)
            text(left+192,y+5,n,14,MUTED,False,"end")
            rect(left+214,y-1,134,2,LINE)
            rect(left+214,y-4,6*rate,8,BLUE if j<half else "#8299b1")
            text(left+405,y+5,f"{rate:.1f}%",14,DARK,False,"end")
            base=left+465
            rect(base,y-14,1,28,LINE)
            color=TEAL if delta>0 else RED if delta<0 else MUTED
            if delta:
                rect(base+min(0,delta)*7,y-5,abs(delta)*7,10,color)
            else:
                rect(base-2,y-2,5,5,MUTED)
            text(left+611,y+5,f"{delta:+d}" if delta else "0",15,color,True,"end")
        rect(left,719,620,1,LINE)
        text(left,749,"Correct decisions vs assigning R69 to the bottom half",15,NAVY,True)
        text(left+620,749,f"{gap:+.0f}  [{lo:+.0f}, {hi:+.0f}]",17,TEAL if lo>0 else NAVY,True,"end")
        text(left,778,"Minimum R69 products with hindsight",15,MUTED)
        text(left+620,778,f'{minimum["r_products"]}    ({minimum["feasible"]} of {minimum["total"]} subsets pass)',15,DARK,True,"end")
        text(left,805,"Storage reduction at that minimum",15,MUTED)
        text(left+620,805,f'{100*float(plans["guard"]["reduction"]):.1f}%',15,DARK,True,"end")
    rect(35,829,W-70,1,LINE)
    text(35,856,"A tie in just one ranking counts as half. Intervals use 2,000 grouped resamples with reassignment and normal recalibration.",15,MUTED)
    text(35,881,"The hindsight limit keeps both the R69 and P61 quality tolerances. It uses labels and cannot be applied to a new product.",15,MUTED)
    put("</g></svg>")
    s="\n".join(body)+"\n"
    ElementTree.fromstring(s)
    return s


def render(tag):
    assert tag=="D141"
    out,audit=collect()
    dst=f.BASE/"figures"/(tag+".svg")
    chart=draw(out)
    if dst.exists():
        assert dst.read_text()==chart
    else:
        dst.write_text(chart)
    info=dict(command='"$PY" -B allocation_plot.py '+tag,source=audit,
              script=f.digest(Path(__file__)),figure=f.digest(dst))
    meta=dst.with_suffix(".json")
    if meta.exists():
        assert json.loads(meta.read_text())==info
    else:
        meta.write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    print(tag,info["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        render(sys.argv[1])
