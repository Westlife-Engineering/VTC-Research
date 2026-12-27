"""Draw the prespecified depth, spatial and dose comparisons from published aggregates."""
from html import escape
import json
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

from control import lock
import frontier as f
from detector_frontier import derived


INK,GRAY,POS,NEG = "#15334e","#49647b","#007568","#b34712"
LINE,PALE,EMPH = "#c9d8df","#f1f5f7","#e3f2ee"
LABEL = {"VisA":"VisA","MVTec":"MVTec AD"}
WIDTH = 1350


class Panel:
    def __init__(self, title, subtitle, height):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
                      f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
                      f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
                      '<g font-family="DejaVu Sans, Arial, sans-serif">']
        self.rect(0,0,WIDTH,height,"#ffffff")
        self.rect(0,0,WIDTH,6,POS)
        self.text(36,46,title,29,b=True)
        self.text(36,78,subtitle,17,GRAY)

    def rect(self,x,y,w,h,c):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(self,x,y,s,n=16,c=INK,b=False,a="start"):
        self.items.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{n}" font-weight="{700 if b else 400}" '
                          f'text-anchor="{a}">{escape(str(s))}</text>')

    def dot(self,x,y,c):
        self.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{c}"/>')

    def line(self,x1,y1,x2,y2,c,w=1):
        self.items.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{c}" stroke-width="{w}" fill="none"/>')

    def interval(self,x,w,y,v,span,digits=2):
        low,point,high=v
        assert low<=high and max(map(abs,v))<=span
        c=POS if point>=0 else NEG
        def proj(z):
            return x+w/2*(1+z/span)
        self.line(x,y,x+w,y,LINE)
        self.line(proj(0),y-11,proj(0),y+11,GRAY)
        self.line(proj(low),y,proj(high),y,c,2.5)
        self.dot(proj(point),y,c)
        s=f"{point:+.{digits}f}  [{low:.{digits}f}, {high:.{digits}f}]"
        self.text(x+w+16,y+5,s,15)

    def finish(self):
        xml="\n".join(self.items+["</g></svg>"])+"\n"
        ElementTree.fromstring(xml)
        return xml


def value(row,k="point"):
    return float(row[k])


def ci(row,k=""):
    assert int(row["valid"])==2000
    return tuple(value(row,(k+"_"+p if k and p!="point" else k or p)) for p in ("lo","point","hi"))


def scale(items,step):
    return max(1,math.ceil(max(abs(x) for v in items for x in v)/step))*step


def quality(src, tag):
    qs,auc={},{}
    for r in f.source(src,tag,"quality"):
        if r["dataset"] not in f.DB:
            continue
        key=r["dataset"],r["arm"]
        assert key not in qs
        qs[key]=f.hit(r)
        auc[key]=float(r["macro_auroc_point"])
    return qs,auc


def depth(src):
    q,auc=quality(src,"S139")
    pairs={}
    for r in derived(src,"D139j","pairs"):
        if r["contrast"]!="stop_thin":
            continue
        ds,a,b,m=(r[k] for k in ("dataset","candidate","reference","metric"))
        assert b==a.replace("stop","thin")
        n=int(r["images"])
        d=int(a.split("stop")[1])
        i=f.METRICS.index(m)
        assert n==f.DEN[f.DB.index(ds)*3+i]
        assert int(r["visual_layer_rows"])==192*d==int(r["ref_visual_layer_rows"])
        assert (int(r["own_alarm"]),int(r["ref_alarm"]))==(q[ds,a][i],q[ds,b][i])
        assert abs(100*(q[ds,a][i]-q[ds,b][i])/n-value(r))<1e-5
        key=ds,a,m
        assert key not in pairs
        pairs[key]=ci(r)
    assert len(pairs)==36
    parents={"R":"r69_mad","A":"ag_random_16"}
    p=Panel("How long does the model need visual rows?",
            "At each budget both paths process the same number of visual rows summed over 28 language layers. Their shapes differ.",943)
    p.rect(34,99,1282,133,PALE)
    p.text(51,123,"All 28 layers run",17,b=True)
    p.text(51,157,"Front-loaded",16,NEG,True)
    p.text(51,204,"Continuous",16,POS,True)
    for i,d in enumerate((7,14,21)):
        x=241+358*i
        p.text(x,123,f"{192*d:,} visual row-layers",16,INK,True)
        for j in range(28):
            p.rect(x+j*6,138,5,24,NEG if j<d else LINE)
            p.rect(x+j*6,210-6*(i+1),5,6*(i+1),POS)
        p.text(x+183,157,f"192 for {d} layers",15)
        p.text(x+183,204,f"{d*192//28} for 28 layers",15)
    p.text(36,271,"Front-loaded minus continuous",21,b=True)
    span=scale([v for (ds,a,m),v in pairs.items() if m!="fpr"],5)
    p.text(1314,271,f"Recall differences in percentage points    |    Horizontal scale ±{span}",15,GRAY,a="end")
    for xx,k in ((45,"Dataset"),(198,"Layout"),(292,"Cut"),(394,"Tiny defects"),(837,"All defects"),(1220,"FP change")):
        p.text(xx,308,k,16,b=True)
    for i,ds in enumerate(f.DB):
        for h,l in enumerate(parents):
            for j,d in enumerate((7,14,21)):
                a=f"z139_{l}_stop{d}"
                y=338+32*(6*i+3*h+j)+8*i
                p.rect(34,y-20,1282,30,EMPH if j==1 else PALE if h==0 else "#fff")
                if j==0:
                    p.text(45,y,LABEL[ds],16,INK,True)
                    p.text(198,y,"R69" if l=="R" else "ag16",16,INK,True)
                p.text(298,y,str(d),16,b=j==1)
                for x,m in ((365,"tiny_recall"),(804,"recall")):
                    p.interval(x,174,y-5,pairs[ds,a,m],span)
                p.text(1261,y,f"{pairs[ds,a,'fpr'][1]:+.2f}",16,INK,False,"middle")
    p.line(36,722,1315,722,LINE)
    p.text(36,757,"Holding the initial layout fixed",20,INK,True)
    p.text(1314,757,"Product-mean AUROC (%) after removing all visual rows at the indicated layer",15,GRAY,a="end")
    for i,ds in enumerate(f.DB):
        x=36+656*i
        for u,label in enumerate((LABEL[ds],"7","14","21","Full depth")):
            p.text(x+(0,182,286,390,496)[u],790,label,16,INK,True)
        for j,(l,b) in enumerate([*parents.items(),("F","Full")]):
            a=[f"z139_{l}_stop{d}" for d in (7,14,21)]+[b]
            y=816+25*j
            p.text(x,y,{"R":"R69","A":"ag16","F":"Full image"}[l])
            for u,arm in enumerate(a):
                p.text(x+182+u*104,y,f"{auc[ds,arm]:.2f}",16,POS if u==3 else INK,b=u==3)
    p.text(36,901,"Highlighted rows test removal after layer 14. FP change is the difference in false positive rates, in points.",15,GRAY)
    p.text(36,926,"Development A. Pointwise 95% intervals from 2,000 paired group draws with normal recalibration. No wall-clock estimate.",15,GRAY)
    return p.finish()



def phase(src):
    q,_=quality(src,"S140")
    data,comparisons={},{}
    for r in derived(src,"D140j","families"):
        ds,g,m=[r[k] for k in ("dataset","family","metric")]
        i=f.METRICS.index(m)
        if g in ("DM","HV"):
            continue
        assert g in "HVDM" and int(r["phases"])==3
        n=int(r["images"])
        assert n==f.DEN[f.DB.index(ds)*3+i]
        count=sum(q[ds,"uniform" if (g,j)==("H",1) else f"g140_{g}{j}"][i] for j in range(3))
        assert int(r["alarms"])==count and abs(value(r)-100*count/(3*n))<1e-4
        if i!=2:
            assert abs(value(r,"mean_area")-1/3)<1e-5
        key=ds,g,m
        assert key not in data
        data[key]=value(r)
    for r in derived(src,"D140j","contrasts"):
        ds,a,b,m=[r[k] for k in ("dataset","candidate","reference","metric")]
        v=ci(r)
        predicted=(sum(data[ds,g,m] for g in a)/len(a)-sum(data[ds,g,m] for g in b)/len(b))
        assert abs(predicted-v[1])<1e-4
        assert (ds,a,b,m) not in comparisons
        comparisons[ds,a,b,m]=v
    assert len(data)==24 and len(comparisons)==30
    p=Panel("Four spatial layouts at 192 visual rows",
            "Each direction has three offsets. Across the offsets each of the 576 positions is selected once. No labels inform the grids.",933)
    modes=("Horizontal","Vertical","Diagonal","Mirrored diagonal")
    for i,g in enumerate("HVDM"):
        x=36+326*i
        p.rect(x,104,299,386,PALE)
        p.text(x+14,135,g+"    "+modes[i],18,INK,True)
        central=(1,1,0,2)[i]
        counts=[0,0,0]
        for u in range(24):
            for v in range(24):
                k=(v,u,u-v,u+v)[i]%3
                counts[k]+=1
                p.rect(x+54+u*8,153+v*8,7,7,POS if k==central else "#cedce3")
        assert counts==[192]*3
        p.text(x+150,369,f"Example offset {central}",15,GRAY,False,"middle")
        for j,label in enumerate(("Mean %","Tiny","All","FP")):
            p.text(x+(13,129,199,258)[j],405,label,15,INK,True,"middle" if j else "start")
        for h,ds in enumerate(f.DB):
            y=437+28*h
            p.text(x+13,y,LABEL[ds],14)
            for j,m in enumerate(f.METRICS):
                p.text(x+(129,199,258)[j],y,f"{data[ds,g,m]:.2f}",15,INK,False,"middle")
    p.text(36,534,"Do diagonals improve recall?",21,INK,True)
    p.text(1314,534,"Differences in percentage points. DM and HV each average six offsets.",16,GRAY,a="end")
    span=scale([v for (d,a,b,m),v in comparisons.items() if m!="fpr"],5)
    for xx,k in ((44,"Dataset"),(194,"Contrast"),(388,"Tiny defects"),(834,"All defects"),(1218,"FP change")):
        p.text(xx,573,k,16,INK,True)
    for h,ds in enumerate(f.DB):
        for i,(a,b) in enumerate((("DM","HV"),("D","H"),("D","V"),("M","H"),("M","V"))):
            y=603+27*(i+5*h)+7*h
            if not i or i%2==1:
                p.rect(35,y-19,1280,26,PALE if i else EMPH)
            if not i:
                p.text(44,y,LABEL[ds],16,INK,True)
            p.text(194,y,a+" − "+b,16,INK,not i)
            for x,m in ((365,"tiny_recall"),(804,"recall")):
                p.interval(x,174,y-6,comparisons[ds,a,b,m],span)
            p.text(1261,y,f"{comparisons[ds,a,b,'fpr'][1]:+.2f}",16,INK,False,"middle")
    p.text(36,886,f"All points use each offset’s own normal calibration. Horizontal scale ±{span} points. Lower false positive rates are better.",15,GRAY)
    p.text(36,912,"Development A. Pointwise 95% intervals share the same 2,000 draws across offsets. Each row reports a mean across separate methods.",15,GRAY)
    return p.finish()



def anchor(src):
    values={}
    for tag in ("D137j","D142j"):
        for r in derived(src,tag,"effects"):
            if r["group"]!="hit":
                continue
            d,j,k=r["dataset"],int(r["donor"]),r["component"]
            assert d in f.DB and j in (0,1) and int(r["used"])==(487 if d=="VisA" else 59)
            for field in ("score","treated_shift"):
                key=tag,d,j,k,field
                assert key not in values
                values[key]=ci(r,field)
    for d in f.DB:
        for j in (0,1):
            for field in ("score","treated_shift"):
                def get(k,tag="D142j"):
                    return values[tag,d,j,k,field]
                assert all(abs(a-b)<1e-8 for a,b in zip(get("Q"),get("Q","D137j")))
                assert abs(get("T-C")[1]-get("t-c")[1]-get("interaction")[1])<1e-5
    p=Panel("Do direct hits change how the model uses other rows?",
            "Hold the 192 positions fixed. Change the selected anchor rows, then compare the same three choices for the remaining rows.",960)
    p.rect(36,103,1278,160,PALE)
    p.text(54,131,"Anchor contrast",17,INK,True)
    for i,(key,txt) in enumerate((
        ("Original","Alter hit rows versus matched ordinary rows using the corresponding intervention tower."),
        ("Toward","Move the same two sets separately toward another normal image, using the smaller distance in each pair."),
        ("Away","Reverse those steps. The anchors move away from the same normal rows."),
        ("Direction","Toward minus away. A directional response should differ from the reversed perturbation."))):
        p.text(54,161+27*i,key,16,INK,True)
        p.text(219,161+27*i,txt,16)
    p.text(36,301,"Changes in the Yes minus No score",21,INK,True)
    p.text(388,339,"Change in exterior contrast",17,INK,True)
    p.text(876,339,"Change in treated shift",17,INK,True)
    p.text(388,365,"Ordinary swap minus hit swap",15,GRAY)
    p.text(876,365,"Hit swap minus original exterior",15,GRAY)
    p.text(40,365,"Dataset",16,INK,True)
    p.text(170,365,"Donor",16,INK,True)
    p.text(250,365,"Anchor",16,INK,True)
    moves=(("D137j","T-C","Original"),("D142j","T-C","Toward"),
           ("D142j","t-c","Away"),("D142j","interaction","Direction"))
    span=scale([v for (tag,d,j,k,m),v in values.items() if k in ("T-C","t-c","interaction")],.25)
    for i,ds in enumerate(f.DB):
        for j in (0,1):
            for h,(tag,k,name) in enumerate(moves):
                y=401+28*(8*i+4*j+h)+9*(2*i+j)
                p.rect(35,y-20,1280,27,EMPH if h==3 else PALE if h==0 else "#fff")
                if h==0:
                    p.text(40,y,LABEL[ds],16,INK,True)
                    p.text(170,y,("First","Last")[j],16,INK,True)
                p.text(250,y,name,16,INK,h==3)
                for x,field in ((388,"score"),(876,"treated_shift")):
                    p.interval(x,171,y-6,values[tag,ds,j,k,field],span,3)
    p.text(36,889,f"Horizontal scale ±{span:g} score units. Predicted signs for Direction are positive on the left and negative on the right.",15,GRAY)
    p.text(36,915,"Each donor reuses the same 487 VisA or 59 MVTec AD tiny images. Pointwise 95% intervals use 2,000 paired group draws.",15,GRAY)
    p.text(36,941,"This is a label-assisted diagnostic on development A. The matched steps use nominal lengths before BF16 rounding.",15,GRAY)
    return p.finish()


PLOTS={"D139j":depth, "D140j":phase, "D142j":anchor}


def build(tag):
    sources={}
    xml=PLOTS[tag](sources)
    out=f.BASE/"figures"/(tag+".svg")
    record=dict(command='"$PY" -B intervention_plot.py '+tag,source=sources,
                script=f.digest(Path(__file__)),
                dependencies={k:f.digest(f.E/k) for k in ("frontier.py","detector_frontier.py")})
    if out.exists():
        assert out.read_text()==xml
    else:
        out.write_text(xml)
    record["figure"]=f.digest(out)
    receipt=out.with_suffix(".json")
    if receipt.exists():
        assert json.loads(receipt.read_text())==record
    else:
        receipt.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(tag,len(sources),record["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        build(sys.argv[1])
