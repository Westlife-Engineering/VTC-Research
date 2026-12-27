"""Show the locked D114j contrasts and how the four fixed layouts of evidence differ."""
from html import escape
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

from control import lock
from detector_frontier import derived
import frontier as f

NAMES={"R":"R69", "M":"Merger-only", "F":"Full"}
VIEWS={"local":"Local", "far":"Other", "common":"Common", "both":"All"}
DATASETS={"VisA":506,"MVTec":60}
INK="#153249"
MUTED="#405d71"
GREEN="#007568"
RUST="#b04c19"
PALE="#dae4e9"
W,H=1320,1030


def collect():
    audit={}
    rows=derived(audit,"D114j","effects")
    data={}
    n_ok={}
    for r in rows:
        a,b,d,m=r["dataset"],r["arm"],int(r["donor"]),r["component"]
        if m not in VIEWS:
            continue
        key=(a,b,d,m)
        assert key not in data and b in NAMES and d in (0,1)
        ok=int(r["ok"])
        assert n_ok.setdefault(a,ok)==ok and 0<ok<=int(r["n"])==DATASETS[a]
        assert int(r["valid"])==int(r["reps"])==2000
        lo,point,hi=[float(r["score"+u]) for u in ("_lo","","_hi")]
        net=float(r["alarm_net"])
        assert lo<=hi and all(math.isfinite(v) for v in (lo,point,hi))
        assert net.is_integer() and abs(net)<=ok
        assert abs(float(r["alarm_pp"])-100*net/ok)<1.e-8
        assert abs(float(r["score_sum"])-point*ok)<1.e-8
        if m=="common":
            for fld,ref in (("shift",point),("alarm_shift_pp",100*net/ok)):
                assert abs(float(r["control_"+fld])-float(r["treated_"+fld])-ref)<1.e-8
        data[key]=(lo,point,hi,int(net))
    assert len(data)==len(DATASETS)*len(NAMES)*2*len(VIEWS)
    return data,n_ok,audit


def draw(data,n_ok):
    # Shared limits across donors, layouts and data sources. Never discard
    # zero or clip an interval to make the smaller contrasts more visible.
    values=[q for x in data.values() for q in x[:3]]
    rough=(max(0.,max(values))-min(0.,min(values)))/5
    order=10**math.floor(math.log10(rough)) if rough else 1.
    tick=next(i*order for i in (1,2,2.5,5,10) if i*order>=rough)
    left=min(-1,math.floor(min(values)/tick))
    right=max(1,math.ceil(max(values)/tick))
    ticks=list(range(left,right+1))
    body=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
          '<title id="t">Where does the model read evidence after an input patch is replaced?</title>',
          '<desc id="d">A paired control replaces a matched unmarked cell. Four readouts restore different cells to their original features. Lines show paired 95 percent intervals on the score contrast for each normal donor.</desc>',
          '<g font-family="DejaVu Sans, Arial, sans-serif">']
    put=body.append
    def rect(x,y,w,h,c):
        put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def text(x,y,s,n=14,c=INK,b=False,align="start"):
        put(f'<text x="{x}" y="{y}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{align}" font-size="{n}">{escape(s)}</text>')
    def line(x,y,u,v,c=PALE,w=1):
        put(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
    def symbol(x,y,d):
        if d:
            rect(round(x-4,2),y-4,8,8,RUST)
        else:
            put(f'<circle cx="{x:.2f}" cy="{y}" r="4.4" fill="{GREEN}"/>')
    rect(0,0,W,H,"#ffffff")
    rect(0,0,W,5,GREEN)
    text(38,41,"Where does the model read the evidence?",28,INK,True)
    text(38,70,"Replace marked cells or matched controls before the vision tower. Keep the original routing, positions and alarm cut.",16,MUTED)
    rect(38,89,W-76,132,"#f1f6f7")
    text(54,114,"Which features enter the language model?",15,INK,True)
    text(54,140,"T = marked cell    C = control cell",14,MUTED)
    for i,(color,label) in enumerate((("#c7d6df","Original features"),("#28678c","Features recomputed after the swap"))):
        rect(55,155+i*23,15,15,color)
        text(82,168+i*23,label,14,MUTED)
    text(537,159,"Swap T",14,INK,True,"end")
    text(537,193,"Swap C",14,INK,True,"end")
    for k,(m,label) in enumerate(VIEWS.items()):
        x=579+174*k
        text(x+69,114,label,15,INK,True,"middle")
        for j,t in ((1,"T"),(5,"C")):
            text(x+20*j+9,135,t,13,MUTED,True,"middle")
        for y,splice in ((144,1),(178,5)):
            for j in range(7):
                new={"local":j==splice,"far":j!=splice,"common":j not in (1,5),"both":True}[m]
                rect(x+20*j,y,17,19,"#28678c" if new else "#c7d6df")
    text(38,252,"Control swap minus marked swap",19,INK,True)
    for i in (0,1):
        x=831+i*200
        symbol(x,246,i)
        text(x+14,251,("First normal donor","Last normal donor")[i],15,MUTED)
    text(38,280,"Positive scores indicate a lower Yes–No margin after the marked swap. The count is the net difference in alarms.",15,MUTED)
    y0=380
    for j,(ds,n) in enumerate(DATASETS.items()):
        start=245+530*j
        width=313
        pos=lambda q:start+width*(q/tick-left)/(right-left)
        text(start,317,("VisA" if not j else "MVTec AD")+f"   ·   {n_ok[ds]} / {n} tiny images",17,INK,True)
        text(start+416,339,"Score",14,MUTED,True,"end")
        text(start+488,339,"Count",14,MUTED,True,"end")
        for i in ticks:
            text(pos(i*tick),355,f"{i*tick:g}",13,MUTED,i==0,"middle")
        for ia,(a,title) in enumerate(NAMES.items()):
            y=y0+ia*188
            if not j:
                text(38,y+10,title,14,INK,True)
                text(38,y+30,"576 rows" if a=="F" else "192 rows",13,MUTED)
            for im,(m,label) in enumerate(VIEWS.items()):
                yy=y+im*43
                if not j:
                    text(143,yy+10,label,14,INK,m in ("far","common"))
                if m=="common":
                    rect(start-12,yy-15,509,41,"#eef6f4")
            for i in ticks:
                x=pos(i*tick)
                line(x,y-15,x,y+153,"#879da7" if i==0 else PALE,1.5 if i==0 else 1)
            for im,m in enumerate(VIEWS):
                for donor in (0,1):
                    yy=y+im*43+donor*17-3
                    lo,q,hi,count=data[ds,a,donor,m]
                    c=RUST if donor else GREEN
                    line(pos(lo),yy,pos(hi),yy,c,2)
                    symbol(pos(q),yy,donor)
                    text(start+416,yy+5,f"{q:+.3f}",14,c,False,"end")
                    text(start+486,yy+5,f"{count:+d}" if count else "0",14,c,True,"end")
            line(start-12,y+161,start+497,y+161)
    text(38,962,"Other pins the swapped cells on each side. Common pins both sets, so exactly the same positions can change on either side.",15,INK,True)
    text(38,988,"Lines show pointwise 95% intervals for the mean score contrast over matched images, using 2,000 grouped bootstrap draws.",14,MUTED)
    text(38,1011,"The same images appear for each donor. Synthetic replacements test sensitivity on development A. They also change nearby background.",14,MUTED)
    put("</g></svg>")
    xml="\n".join(body)+"\n"
    ElementTree.fromstring(xml)
    return xml


def render(tag):
    assert tag=="D114j"
    data,ok,sources=collect()
    out=f.BASE/"figures"/(tag+".svg")
    body=draw(data,ok)
    if out.exists():
        assert out.read_text()==body
    else:
        out.write_text(body)
    record=dict(command='"$PY" -B propagation_plot.py '+tag,source=sources,
                script=f.digest(Path(__file__)),figure=f.digest(out))
    meta=out.with_suffix(".json")
    if meta.exists():
        assert json.loads(meta.read_text())==record
    else:
        meta.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(tag,len(data),ok,record["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        render(sys.argv[1])
