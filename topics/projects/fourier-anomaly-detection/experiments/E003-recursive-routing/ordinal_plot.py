"""D143. A constructive example and the empirical limits on its explanation."""
import json
from pathlib import Path
import sys

from control import lock
from detector_frontier import derived
import frontier as f
from intervention_plot import Panel, INK, GRAY, POS, NEG, LINE, PALE, EMPH, LABEL

DEPS=("intervention_plot.py","frontier.py","detector_frontier.py")
FIELDS=("incompatible","four","score_only","shift_only")
RADII=("1/65536","1/16","1/8")
DEN={"VisA":487,"MVTec":59}


def inputs(src):
    tests={}
    for r in derived(src,"D143","rates"):
        if r["measure"] not in FIELDS:
            continue
        d,m,e,j=r["dataset"],r["measure"],r["epsilon"],r["donor"]
        key=d,m,e,j
        assert int(r["valid"])==2000 and int(r["n"])==DEN[d] and key not in tests
        n=int(r["count"])
        x,lo,hi=[float(r[k]) for k in ("point","lo","hi")]
        assert abs(100*n/DEN[d]-x)<1e-8 and 0<=lo<=hi<=100
        tests[key]=(n,x,lo,hi)
    assert len(tests)==2*4*3*4
    for d in DEN:
        for e in RADII:
            for m in FIELDS:
                a,b,t,u=[tests[d,m,e,j][0] for j in ("0","1","both","either")]
                assert t<=min(a,b) and a+b==t+u
            for j in ("0","1","both","either"):
                full,four,left,right=[tests[d,m,e,j][0] for m in FIELDS]
                assert full>=four>=max(left,right)
        for m in FIELDS:
            counts=[tests[d,m,e,"both"][0] for e in RADII]
            assert counts==sorted(counts,reverse=True)
    return tests


def draw(tests):
    p=Panel("Do the measured interactions rule out scalar addition?",
         "One value per anchor plus one per exterior, followed by a nondecreasing function. Each image and donor can have a different rule.",930)
    p.text(39,127,"A counterexample",21,b=True)
    p.text(39,155,"Constructed scores from max(0, anchor + exterior)",16,GRAY)
    rows=("Original","Hit toward","Hit away","Ordinary toward","Ordinary away")
    u=(0,1,-1,0,0)
    v=(0,1,-1)
    grid=[[max(0,x+y) for y in v] for x in u]
    for x,l in ((44,"Anchor"),(255,"Value"),(367,"0"),(455,"+1"),(543,"−1")):
        p.text(x,193,l,16,INK,True)
    for i,label in enumerate(rows):
        y=228+36*i
        p.text(44,y,label,16)
        p.text(272,y,str(u[i]),16,INK,a="middle")
        for j,z in enumerate(grid[i]):
            x=372+91*j
            p.rect(x-40,y-22,81,31,[PALE,"#a2dcca",POS][z])
            p.text(x,y,str(z),17,INK if z<2 else "#ffffff",True,"middle")
    contrast=[r[1]-r[2] for r in grid]
    assert contrast==[1,2,0,1,1]
    p.line(638,111,638,393,LINE)
    p.text(680,127,"The very same curve produces an interaction",21,INK,True)
    p.text(680,164,"Compare the last two columns within each row.",17,GRAY)
    p.text(680,207,"Moving toward the normal anchor",17,INK,True)
    p.text(680,236,"Hit contrast 2   −   Ordinary contrast 1   =   +1",17)
    p.text(680,274,"Moving away from the normal anchor",17,INK,True)
    p.text(680,303,"Hit contrast 0   −   Ordinary contrast 1   =   −1",17)
    p.rect(671,326,637,60,EMPH)
    p.text(688,362,"Difference between directions    +1 − (−1)  =  +2",18,POS,True)
    p.line(36,416,1314,416,LINE)
    p.text(38,456,"Actual images that contradict the model with both donors",21,INK,True)
    p.text(38,488,"Each score may move by the stated tolerance. Points and group bootstrap intervals show the share of matched tiny-defect images.",16,GRAY)
    for x,name in ((42,"Scores tested"),(263,"Tolerance"),(435,"VisA    /    487 images"),(896,"MVTec AD    /    59 images")):
        p.text(x,531,name,17,INK,True)
    labels=("All 15","All 15","All 15","4 anchors × 3","Score contrast, 8","Treated shift, 8")
    keys=[(FIELDS[0],e) for e in RADII]+[(m,RADII[1]) for m in FIELDS[1:]]
    for i,(m,e) in enumerate(keys):
        y=571+39*i+(i//3)*13
        p.rect(34,y-25,1282,35,EMPH if i==1 else PALE if i%2==0 else "#ffffff")
        p.text(44,y,labels[i],16,INK,b=i==1)
        p.text(269,y,"1/65,536" if e=="1/65536" else e,16,INK,b=i==1)
        for j,d in enumerate(f.DB):
            x=410+459*j
            n,point,lo,hi=tests[d,m,e,"both"]
            assert max(point,hi)<=70
            p.line(x,y-6,x+180,y-6,LINE)
            p.line(x+180*lo/70,y-6,x+180*hi/70,y-6,POS,3)
            p.dot(x+180*point/70,y-6,POS)
            p.text(x+196,y,f"{n}    {point:.1f}%  [{lo:.1f}, {hi:.1f}]",16,b=i==1)
    p.line(34,670,1316,670,LINE)
    p.text(36,830,"Every axis spans 0–70%. The shaded green row is the primary test. A smaller set of scores can expose fewer contradictions.",15,GRAY)
    p.text(36,857,"The two eight-score tests retain the four altered anchors and only the two exterior conditions used by that contrast.",15,GRAY)
    p.text(36,884,"Development A, 2,000 paired draws. A compatible table need not prove that the network actually adds two scalars.",15,GRAY)
    return p.finish()


def build(tag):
    assert tag=="D143"
    src={}
    chart=draw(inputs(src))
    out=f.BASE/"figures"/(tag+".svg")
    if out.exists():
        assert out.read_text()==chart
    else:
        out.write_text(chart)
    record=dict(command='"$PY" -B ordinal_plot.py '+tag,source=src,script=f.digest(Path(__file__)),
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
