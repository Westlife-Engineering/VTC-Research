"""DScale11. A paired forest plot for the predeclared 20 loss contrasts."""
import argparse
import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from .locks import digest
from .score_io import check

NETS = {"m512":("MLP-512","#006d68"), "t320":("Transformer-320","#734998")}
LABELS = {
    "camera":"Another camera view", "new":"A new object",
    "route_plus":"Rotate the route forward", "route_minus":"Rotate the route backward",
    "support2":"Another normal reference", "options":"Reorder answer options",
    "coarse_first":"Axis in place of visibility", "coarse_last":"Axis in place of quadrant",
    "factored":"Two axis questions", "reword":"Rephrase two questions",
}
SECTIONS = {0:"Images",2:"Same image",6:"Spatial supervision"}
PLAN = "6a10807487125a6c98dd42f95e4d5d6445883dd0574b724301ec00e6f7c4fa42"


def values(primary, other, width):
    check(math.isfinite(width) and width>=0,"width")
    def key(r):
        check(r["policy"]=="576" and r["contrast"].endswith("_minus_replay")
              and int(r["draws"])==2000,"wrong contrast")
        a=r["arch"]
        check(int(r[a+"_control_step"])==int(r[a+"_arm_step"])==576,"wrong step")
        return a,r["contrast"].removesuffix("_minus_replay")
    ans={}
    for r in other:
        if (r["policy"],r["metric"],r["subset"])!=("576","singles","visible") or r["arch"] not in NETS:
            continue
        k=key(r)
        b,c,u,l=(int(r[x]) for x in ("before_count","after_count","up","down"))
        check(k not in ans and int(r["n"])==288 and 0<=l<=b<=288 and 0<=u<=288-b
              and b+u-l==c and math.isclose((u-l)/288,float(r["delta"]),abs_tol=1e-10),"answer changes")
        ans[k]=b,u,l
    out={}
    for r in primary:
        k=key(r)
        check(k not in out and k in ans and r["metric"]=="ce" and r["subset"]=="all"
              and int(r["n"])==576, "primary key")
        b,e,v,lo,hi,x,y=(float(r[z]) for z in ("before","after","delta","lo","hi","sim_lo","sim_hi"))
        check(all(map(math.isfinite,(b,e,v,lo,hi,x,y))) and b>0 and e>0 and lo<=hi
              and max(abs(e-b-v),abs(v-x-width),abs(y-v-width))<=1e-10, "CE or interval")
        out[k]=b,v,lo,hi,x,y,*ans[k]
    check(set(ans)==set(out)=={(a,m) for a in NETS for m in LABELS},"coverage")
    for a in NETS:
        bs=[out[a,m] for m in LABELS]
        check(max(r[0] for r in bs)-min(r[0] for r in bs)<1e-10 and
              len(set(r[6] for r in bs))==1,"inconsistent replay")
    return out


def load(src,sha):
    path=src/"summary.json"
    check(digest(path)==sha,"summary")
    meta=json.loads(path.read_bytes())
    check(meta["study"]=="DScale11" and meta["plan_sha256"]==PLAN and meta["panel"]=="a6_recheck"
          and meta["products"]==24 and meta["draws"]==2000 and meta["crosschecked"]==540,
          "wrong panel or family")
    def table(name):
        f=src/(name+".csv")
        check(digest(f)==meta["outputs"][f.name],"changed "+name)
        with f.open() as stream:
            return list(csv.DictReader(stream))
    return values(table("primary"),table("exploratory"),meta["simultaneous_half_width"])


def render(cells):
    ink,muted,grid="#132e44","#405970","#dde5ed"
    root=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","width":"1440","height":"1010",
                            "viewBox":"0 0 1440 1010","role":"img","aria-labelledby":"title desc"})
    ET.SubElement(root,"title",id="title").text="DScale11. Equal updates and answer counts"
    ET.SubElement(root,"desc",id="desc").text=(
        "Paired change in cross-entropy after 192 more updates compared with image replay. "
        "Dots to the left favor the change. Separate counts show newly correct and lost three-answer cases.")
    canvas=ET.SubElement(root,"g",{"font-family":"DejaVu Sans, sans-serif"})
    def mark(kind,**kw):
        return ET.SubElement(canvas,kind,{k.replace("_","-"):str(v) for k,v in kw.items()})
    def txt(x,y,value,size=16,c=ink,mid=False,bold=False):
        mark("text",x=x,y=y,font_size=size,fill=c,text_anchor="middle" if mid else "start",
             font_weight="bold" if bold else "normal").text=str(value)
    def line(x,y,end,h,color,width=1):
        mark("line",x1=x,x2=end,y1=y,y2=h,stroke=color,stroke_width=width,stroke_linecap="round")
    def signed(v):
        return f"{v:+.3f}".replace("-","−") if abs(v)>=.0005 else "0.000"
    extent=max(abs(x) for row in cells.values() for x in row[1:6])
    bound=max(.02,math.ceil(extent/.02)*.02)
    mark("rect",width=1440,height=1010,fill="white")
    txt(38,41,"DScale11     /     REAL-IAD     •     64 QUERY AND 16 REFERENCE VISUAL TOKENS",15,muted,bold=True)
    txt(38,86,"How should we use the next 1,536 training examples?",33,bold=True)
    txt(38,124,"Each branch adds 192 updates and 4,608 answers to the same 384-step checkpoint for its network.",19,muted)
    txt(38,190,"Change from replay",19,bold=True)
    txt(38,218,"Compared at step 576",15,muted)
    positions={}
    y=266
    for i,m in enumerate(LABELS):
        if i in SECTIONS:
            mark("rect",x=31,y=y-19,width=1378,height=34,rx=4,fill="#edf2f7")
            txt(44,y+4,SECTIONS[i].upper(),14,muted,bold=True)
            y+=43
        txt(45,y+6,LABELS[m],17)
        positions[m]=y
        line(38,y+22,1406,y+22,grid)
        y+=48
    for i,(a,(network,color)) in enumerate(NETS.items()):
        ox=332+545*i
        mid=ox+146
        def xval(v):
            return mid+146*v/bound
        base=cells[a,"camera"]
        txt(ox,169,network,22,color,bold=True)
        txt(ox+234,168,f"Replay  {base[0]:.3f} CE   ·   {base[6]} / 288",16,muted)
        txt(mid,203,"Lower loss  ←      Δ CE      →  Higher loss",15,muted,True)
        txt(ox+350,214,"Δ CE",16,muted,True,True)
        txt(ox+464,204,"All correct",15,muted,True,True)
        txt(ox+464,228,"Gains / losses",15,muted,True)
        for tick in (-bound,-bound/2,0,bound/2,bound):
            tx=xval(tick)
            txt(tx,233,"0" if tick==0 else f"{tick:.2f}".replace("-","−"),14,muted,True)
            for first,last in (("camera","new"),("route_plus","options"),("coarse_first","reword")):
                line(tx,positions[first]-22,tx,positions[last]+19,"#899dac" if not tick else grid,
                     1.8 if not tick else .9)
        for m,yp in positions.items():
            _,v,l,h,x,y,_,u,lost=cells[a,m]
            line(xval(x),yp,xval(y),yp,"#849cac",2)
            for t in (x,y):
                line(xval(t),yp-4,xval(t),yp+4,"#849cac",1.7)
            line(xval(l),yp,xval(h),yp,color,5)
            mark("circle",cx=xval(v),cy=yp,r=6.1,fill=color,stroke="white",stroke_width=1.8)
            txt(ox+350,yp+6,signed(v),17,color,True,True)
            txt(ox+464,yp+6,f"{u} / {lost}",17,ink,True)
    line(46,893,101,893,NETS["m512"][1],5)
    txt(116,899,"Individual 95% interval",16)
    line(395,893,452,893,"#849cac",2)
    for x in (395,452):
        line(x,889,x,897,"#849cac",2)
    txt(465,899,"Simultaneous 95% band for 20 contrasts",16)
    txt(895,899,"2,000 paired resamples of 24 product groups",16,muted)
    txt(38,940,"CE averages the three questions on 576 separate objects. Negative differences favor the alternative.",17,muted)
    txt(38,972,"Gains and losses count exact three-answer changes on 288 visible defects. One training seed.",17,muted)
    return ET.tostring(root,encoding="utf-8",xml_declaration=True)+b"\n"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    data=render(load(a.source,a.sha256))
    ET.fromstring(data)
    with a.out.open("xb") as f:
        f.write(data)
    print(a.out,digest(a.out))


if __name__=="__main__":
    main()
