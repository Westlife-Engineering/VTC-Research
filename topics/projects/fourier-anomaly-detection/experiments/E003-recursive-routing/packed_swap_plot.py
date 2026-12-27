"""R144. Conditional matched perturbation contrasts, from the registered A tables only."""
import json
import math
from pathlib import Path
import sys

from control import lock
from detector_frontier import derived
import frontier as f
from intervention_plot import Panel, INK, GRAY, POS, LINE, PALE, EMPH, LABEL, ci, scale

DEPS=("intervention_plot.py","frontier.py","detector_frontier.py")
POLICIES={"r94_11":"R69 / 11","ag_random_16":"ag16"}
ORDER=[(d,a) for d in LABEL for a in POLICIES]
CONTRASTS=("S-F","C-N","U-C")


def inputs(src):
    values={key:{} for key in ORDER}
    info={}
    for r in derived(src,"D144j","effects"):
        if r["group"]!="all":
            continue
        key=r["dataset"],r["base"]
        x=int(r["n"]),int(r["changed"]),float(r["mean_m"])
        assert x[0]=={"VisA":1516,"MVTec":865}[key[0]]
        assert x==info.setdefault(key,x) and r["measure"] not in values[key]
        values[key][r["measure"]]=ci(r)
    for row in values.values():
        for contrast in CONTRASTS:
            a,b=contrast.split("-")
            assert math.isclose(row[contrast][1],row[a][1]-row[b][1],abs_tol=1e-7)
        assert math.isclose(row["N"][1],row["S_O"][1],abs_tol=1e-7)
    return info,values


def draw(info,values):
    p=Panel("What changes when the attention windows are packed?",
            "Only the query tower implementation changes. Every intervention sends 192 original positions to all 28 language layers.",878)
    p.text(36,124,"Follow both paths from the original to the packed readout",20,INK,True)
    p.text(40,161,"Features",16,GRAY)
    p.text(224,161,"Original layout",16,GRAY,True,"middle")
    p.text(447,161,"Packed layout",16,GRAY,True,"middle")
    for i,(name,left,right) in enumerate((("Original","OO","OP"),("Packed","PO","PP"))):
        y=206+88*i
        p.text(40,y+5,name,17,INK,True)
        for x,t in ((224,left),(447,right)):
            p.rect(x-63,y-25,126,50,EMPH if t[0]==t[1] else PALE)
            p.text(x,y+6,t,18,INK,True,"middle")
            p.line(x,231,x,269,GRAY,2)
        p.line(287,y,384,y,POS,3)
    p.text(335,247,"S",16,POS,True,"middle")
    p.text(253,255,"F",16,GRAY,True)
    p.line(576,147,576,329,LINE)
    for i,(label,text) in enumerate((
            ("S","Change the layout at fixed features. Average both rows."),
            ("F","Change the features at fixed layout. Average both columns."),
            ("N","Change only the original layout to the packed one."),
            ("C","Same removals as N. Add random cells outside both layouts."),
            ("U","Same additions as C. Randomly remove the same count."))):
        y=165+38*i
        p.text(616,y,label,17,INK,True)
        p.text(660,y,text,16)
    p.line(35,349,1315,349,LINE)
    p.text(35,390,"Mean absolute movement of the Yes minus No log score",20,INK,True)
    columns=[(37,"Dataset"),(185,"Policy"),(320,"Any swap"),(478,"Cells out"),(657,"S"),(778,"F"),
             (900,"N"),(1020,"C"),(1140,"U"),(1260,"OO to PP")]
    for i,(x,name) in enumerate(columns):
        p.text(x,427,name,15,INK,True,"middle" if i>=4 else "start")
    for i,(d,a) in enumerate(ORDER):
        n,c,m=info[d,a]
        y=460+33*i
        if i%2==0:
            p.rect(29,y-23,1292,32,PALE)
        row=values[d,a]
        for j,v in enumerate([LABEL[d],POLICIES[a],f"{100*c/n:.1f}%",f"{m:.2f}",
                              *(f"{row[key][1]:.3f}" for key in ("S","F","N","C","U","total"))]):
            p.text(columns[j][0],y,v,16,INK,j==1,"middle" if j>=4 else "start")
    span=scale((row[k] for row in values.values() for k in CONTRASTS),0.05)
    p.text(35,618,"Which change moves the score more?",20,INK,True)
    for j,label in enumerate(("S − F    Layout vs. features","C − N    Random vs. chosen additions","U − C    Random vs. actual removals")):
        p.text(243+361*j,653,label,15,INK,True)
    for i,(d,a) in enumerate(ORDER):
        y=687+34*i
        p.text(34,y+5,LABEL[d],15)
        p.text(142,y+5,POLICIES[a],15,INK,True)
        for j,k in enumerate(CONTRASTS):
            p.interval(244+361*j,120,y,values[d,a][k],span,3)
    p.text(35,831,f"All axes span ±{span:.2f} score units. Development A, 2,000 paired group draws, pointwise 95% intervals. Cells out is a mean over all images.",15,GRAY)
    p.text(35,856,"C and U average two fixed seeds. Absolute score movement can produce either a correction or a new error.",15,GRAY)
    return p.finish()


def build(tag):
    assert tag=="D144j"
    src={}
    chart=draw(*inputs(src))
    out=f.BASE/"figures"/(tag+".svg")
    if out.exists():
        assert out.read_text()==chart
    else:
        out.write_text(chart)
    record=dict(command='"$PY" -B packed_swap_plot.py '+tag,source=src,script=f.digest(Path(__file__)),
                dependencies={k:f.digest(f.E/k) for k in DEPS},figure=f.digest(out))
    receipt=out.with_suffix(".json")
    if receipt.exists():
        assert json.loads(receipt.read_text())==record
    else:
        receipt.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(tag,len(src),record["figure"])


if __name__=="__main__":
    with lock("timing",shared=True):
        build(sys.argv[1])
