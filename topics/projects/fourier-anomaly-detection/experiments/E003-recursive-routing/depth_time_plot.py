"""TA12. Join the fixed depth comparison to the exact parent and quality controls."""
import json
from pathlib import Path
import sys

from control import lock
import frontier as f
from detector_frontier import derived
from intervention_plot import Panel, INK, GRAY, POS, NEG, LINE, PALE, EMPH, LABEL, quality, scale


DEPS=("intervention_plot.py","frontier.py","detector_frontier.py")
PARENTS={"R":"r94_11","A":"ag_random_16"}
NAME={"R":"R69 scheduled","A":"ag16"}
NATIVE={"r94_11":"r69_mad","ag_random_16":"ag_random_16","Full":"Full"}


def inputs(src):
    q,_=quality(src,"S139")
    contrasts=f.source(src,"S139","pairs")
    passes=f.source(src,"TA12","passes")
    event=derived(src,"DTA12e","pairs")
    times={r["arm"]:r for r in passes if r["pass_id"]=="both"}
    expected={"Full",*PARENTS.values(),*(f"z139_{layout}_{mode}21" for layout in PARENTS for mode in ("stop","thin"))}
    assert set(times)==expected and all(int(row["observed"])==400 for row in times.values())
    runs={k.split("/")[1]:v["run"] for k,v in src.items()}
    def parents(tag):
        return json.loads((f.BASE/"runs"/(runs[tag]+".json")).read_text())["parent_run_ids"]
    assert runs["TA12"] in parents("DTA12e") and runs["S139"] in parents("TA12")
    ratios={}
    for r in event:
        if r["dataset"]!="mixed" or r["filter"]!="all":
            continue
        a,b=r["candidate"],r["reference"]
        assert (a,b) not in ratios and int(r["observations"])==400 and int(r["images"])==200
        for m in ("p50","p95"):
            x,y=(float(r[f"{k}_{m}_point"]) for k in ("candidate","reference"))
            assert abs(float(times[a][m+"_ms"])-x)<.00021 and abs(float(times[b][m+"_ms"])-y)<.00021
            assert abs(x/y-float(r["ratio_"+m+"_point"]))<3e-6 and int(r["ratio_"+m+"_valid"])==2000
        ratios[a,b]=r
    assert len(ratios)==10
    parts=[]
    for l,parent in PARENTS.items():
        a,b=[f"z139_{l}_{mode}21" for mode in ("stop","thin")]
        for child,label in ((a,"192 to 0"),(b,"144 throughout")):
            rule=[]
            for j,d in enumerate(f.DB):
                v,=[w for w in contrasts if (w["candidate"],w["reference"],w["dataset"])==(child,NATIVE[parent],d)]
                passed=True
                for i,m in enumerate(f.METRICS):
                    delta=q[d,child][i]-q[d,NATIVE[parent]][i]
                    den=f.DEN[3*j+i]
                    assert abs(100*delta/den-float(v[m+"_point"]))<1e-5
                    passed &= (100*delta<=den if i==2 else 100*delta>=-2*den)
                rule.append(passed)
            parts.append((l,label,child,parent,rule))
        parts.append((l,"Transfer vs 144",a,b,None))
    return times,ratios,parts,q


def change(r):
    return tuple((float(r["ratio_p50_"+k])-1)*100 for k in ("lo","point","hi"))


def draw(times,ratios,parts,q):
    p=Panel("TA12   |   How much does the final quarter cost?",
            "Each layout chooses 192 rows. Transfer removes them after layer 21. The narrower path keeps 144 rows across all 28 layers.",879)
    p.text(38,124,"Complete requests",21,INK,True)
    p.text(1310,124,"Time in ms     |     Counts for tiny detections, all detections and false positives",16,GRAY,a="end")
    for x,k in ((44,"Layout"),(264,"Visual rows"),(503,"Layer sum"),(670,"P50"),(791,"P95"),(904,"VisA"),(1120,"MVTec AD")):
        p.text(x,163,k,16,INK,True)
    rows=[("Full image","576 throughout","Full",576*28)]
    for l,parent in PARENTS.items():
        rows.append((NAME[l],"192 throughout",parent,192*28))
        rows.extend((NAME[l],label,a,4032) for layout,label,a,_,rule in parts if layout==l and rule is not None)
    for i,(name,label,method,n) in enumerate(rows):
        y=196+i*32
        strong=label=="192 to 0"
        p.rect(34,y-22,1282,30,EMPH if strong else PALE if i in (1,4) else "#ffffff")
        p.text(44,y,name,17,INK,b=True)
        p.text(264,y,label,17,POS if strong else INK,b=strong)
        p.text(582,y,f"{n:,}",17,INK,a="end")
        for k,m in enumerate(("p50","p95")):
            p.text(722+118*k,y,f"{float(times[method][m+'_ms']):.2f}",17,INK,a="end")
        for j,d in enumerate(f.DB):
            p.text(905+j*215,y," / ".join(map(str,q[d,NATIVE.get(method,method)])),17,INK,b=strong)
    p.line(35,418,1314,418,LINE)
    p.text(38,458,"P50 change against each 192-row parent",21,INK,True)
    p.text(1310,458,"Last line in each group compares equal visual layer sums",16,GRAY,a="end")
    for x,s in ((44,"Layout"),(264,"Contrast"),(489,"Faster  ←   %   →  Slower"),(760,"Change [95%]"),(1014,"Quality"),(1194,"Time")):
        p.text(x,500,s,16,INK,True)
    span=scale([change(ratios[a,b]) for _,_,a,b,_ in parts],2)
    for i,(l,name,a,b,rule) in enumerate(parts):
        y=534+i*34+(i//3)*12
        r=ratios[a,b]
        p.rect(34,y-22,1282,32,PALE if rule is not None else EMPH)
        p.text(44,y,NAME[l],17,INK,b=True)
        p.text(264,y,name,17)
        v=change(r)
        def proj(x):
            return 598+121*x/span
        p.line(477,y-6,719,y-6,LINE)
        p.line(598,y-17,598,y+5,GRAY)
        c=POS if v[1]<0 else NEG
        p.line(proj(v[0]),y-6,proj(v[2]),y-6,c,3)
        p.dot(proj(v[1]),y-6,c)
        p.text(760,y,f"{v[1]:+.2f} [{v[0]:+.2f}, {v[2]:+.2f}]",16)
        if rule is not None:
            ok=(float(r["ratio_p50_point"])<=.95 and float(r["ratio_p50_hi"])<1 and float(r["ratio_p95_point"])<=1.05)
            p.text(1014,y,"Within limits" if all(rule) else "Outside limits",16,POS if all(rule) else NEG,True)
            p.text(1194,y,"Passed" if ok else "Missed",16,POS if ok else NEG,True)
        else:
            p.text(1014,y,"Equal row budget",16,GRAY)
    p.text(36,760,"Layer sum counts visual rows across language layers. Both compressed paths pay for 192 selection steps.",15,GRAY)
    p.text(36,787,"Time requires at least 5% saved, a P50 ratio interval below one, and a P95 ratio up to 1.05. All 2,800 requests retained.",15,GRAY)
    p.text(36,814,"Per dataset, both recalls may fall by up to 2 points and false positives may rise by up to 1 point. These are point estimates.",15,GRAY)
    p.text(36,841,"Development A. Paired resampling by group, 2,000 draws. The conditional choice of depth used these quality data.",15,GRAY)
    return p.finish()


def build(tag):
    assert tag=="TA12"
    src={}
    chart=draw(*inputs(src))
    out=f.BASE/"figures"/(tag+".svg")
    if out.exists():
        assert out.read_text()==chart
    else:
        out.write_text(chart)
    record=dict(command='"$PY" -B depth_time_plot.py '+tag,source=src,script=f.digest(Path(__file__)),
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
