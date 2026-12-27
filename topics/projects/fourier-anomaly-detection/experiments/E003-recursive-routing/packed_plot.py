"""TA11. One six-arm paired clock, accompanied by each implementation's own quality evidence."""
import json
import math
from pathlib import Path
import sys

from control import lock
from detector_frontier import derived
import frontier as f
from intervention_plot import Panel, INK, GRAY, POS, NEG, LINE, PALE, EMPH, LABEL, quality
import packed_plan as plan


NAMES={"Full":"Full input","r94_11":"R69 scheduled","ag_random_16":"ag16"}
ORDER=("Full","ag_random_16","r94_11")
DEPS=("intervention_plot.py","frontier.py","detector_frontier.py","packed_plan.py")


def inputs(src):
    full=derived(src,"D138t","arms")
    pairs=derived(src,"D138t","pairs")
    decision=derived(src,"D138t","decision")
    first=f.source(src,"TA11","passes")
    quality_pairs=f.source(src,"S138","pairs")
    q,_=quality(src,"S138")
    run={k.split("/")[1]:v["run"] for k,v in src.items()}
    def parents(tag):
        return json.loads((f.BASE/"runs"/(run[tag]+".json")).read_text())["parent_run_ids"]
    assert run["TA11"] in parents("D138t")
    ids={v["arm"]:v for v in first if v["pass_id"]=="both"}
    times={v["arm"]:v for v in full if v["dataset"]=="mixed"}
    assert set(ids)==set(times)==set(plan.ARMS)
    for a,v in times.items():
        assert int(v["observations"])==int(ids[a]["observed"])==400
        for metric in ("p50","p95"):
            assert int(v[metric+"_valid"])==2000
            assert abs(float(ids[a][metric+"_ms"])-float(v[metric+"_point"]))<.00021
    comparisons={(v["candidate"],v["reference"]):v for v in pairs if
                 (v["dataset"],v["direction"],v["filter"])==("mixed","both","all")}
    assert set(comparisons)==set(map(tuple,plan.PAIRS))
    for (a,b),r in comparisons.items():
        for m in ("p50","p95"):
            x,y=(float(times[c][m+"_point"]) for c in (a,b))
            assert int(r["observations"])==400 and int(r["ratio_"+m+"_valid"])==2000
            assert abs(x/y-float(r["ratio_"+m+"_point"]))<3.e-6
            assert abs(x-y-float(r["delta_"+m+"_point"]))<.0003
    desc={plan.base(v["candidate"]):v for v in decision}
    assert len(decision)==len(desc)==len(ORDER) and set(desc)==set(ORDER)
    results={}
    for key in ORDER:
        a,b=plan.packed(key),plan.reuse(key)
        r=comparisons[a,b]
        c=desc[key]
        assert (c["candidate"],c["reference"])==(a,b)
        assert abs(float(c["saved_ms"])+float(r["delta_p50_point"]))<.0002
        assert (c["supported"]=="True")== (float(c["saved_ms"])>=20 and float(r["ratio_p50_hi"])<1)
        assert (c["tail_cost"]=="True")== (float(r["ratio_p95_point"])>1.05)
        results[key]=[]
        for j,d in enumerate(f.DB):
            v,=[z for z in quality_pairs if (z["dataset"],z["candidate"],z["reference"])==(d,a,key)]
            flags=[]
            for i,m in enumerate(f.METRICS):
                y=q[d,a][i]-q[d,key][i]
                den=f.DEN[j*3+i]
                assert abs(float(v[m+"_point"])-100*y/den)<1e-5 and int(v[m+"_valid"])==2000
                edge=float(v[m+("_hi" if i==2 else "_lo")])
                # Booleans are for the point constraints. Report uncertainty separately.
                flags.append(100*y<=den if i==2 else 100*y>=-2*den)
                assert math.isfinite(edge)
            results[key].append(all(flags))
    return times,comparisons,desc,q,results


def draw(times,pairs,desc,q,guard):
    p=Panel("TA11   |   Does packing the local windows save time?",
            "RTX 3090, one request at a time. The timer covers decoded RGB through the first Yes and No scores on the host.",875)
    p.text(38,125,"One paired session, 2,400 requests",21,INK,True)
    p.text(1310,125,"Medians and 95th percentiles in milliseconds",16,GRAY,a="end")
    for x,l in ((43,"Layout"),(238,"Local attention"),(535,"Median time"),(875,"P50"),(986,"P95"),(1090,"Saved at P50 [95%]")):
        p.text(x,169,l,16,INK,True)
    span=math.ceil(max(float(t["p50_point"]) for t in times.values())/100)*100
    for i,k in enumerate(ORDER):
        for j,a in enumerate((plan.reuse(k),plan.packed(k))):
            y=203+36*(2*i+j)+7*i
            t=times[a]
            p.rect(34,y-23,1282,33,EMPH if j else PALE)
            p.text(43,y,NAMES[k],17,INK,True)
            p.text(238,y,"36 windows" if j else "Shared mask",16,POS if j else GRAY,b=bool(j))
            ms=float(t["p50_point"])
            p.rect(410,y-14,409*ms/span,11,POS if j else GRAY)
            for u,m in enumerate(("p50","p95")):
                p.text(941+u*112,y,f"{float(t[m+'_point']):.2f}",17,INK,False,"end")
            if j:
                c=pairs[a,plan.reuse(k)]
                x,lo,hi=(-float(c["delta_p50_"+z]) for z in ("point","hi","lo"))
                p.text(1300,y,f"{x:+.2f} [{lo:.2f}, {hi:.2f}]",16,INK,True,"end")
    p.text(410,436,"0",14,GRAY)
    p.text(819,436,f"{span} ms",14,GRAY,a="end")
    p.line(35,459,1315,459,LINE)
    p.text(38,497,"Quality after recalibration",21,INK,True)
    p.text(1310,497,"Tiny detections   /   All detections   /   False positives",16,GRAY,a="end")
    for x,s in ((43,"Layout"),(235,"Library"),(410,"Original counts"),(657,"Packed counts"),(908,"Quality points"),(1101,"Time test")):
        p.text(x,539,s,16,INK,True)
    for i,k in enumerate(ORDER):
        for j,d in enumerate(f.DB):
            y=573+31*(2*i+j)+6*i
            p.rect(34,y-21,1282,29,PALE if i!=1 else "#ffffff")
            if not j:
                p.text(43,y,NAMES[k],17,INK,True)
            p.text(235,y,LABEL[d])
            for u,a in enumerate((k,plan.packed(k))):
                p.text(410+u*247,y,"  /  ".join(map(str,q[d,a])),17,INK,b=bool(u))
            ok=guard[k][j]
            p.text(908,y,"Within limits" if ok else "Outside limits",16,POS if ok else NEG,True)
            if not j:
                v=desc[k]
                status="Tail cost" if v["tail_cost"]=="True" else "Passed" if v["supported"]=="True" else "Below target"
                p.text(1101,y,status,16,INK,True)
    p.text(36,785,"Original counts use the historical query path. Shared masks reproduced its scores on the measured inputs.",15,GRAY)
    p.text(36,809,"Quality limits are 2 points of recall loss and 1 point of false positive increase, per dataset. These are point estimates.",15,GRAY)
    p.text(36,833,"The time test requires at least 20 ms saved and a P50 ratio interval below one. A P95 increase above 5% is flagged.",15,GRAY)
    p.text(36,857,"Development A. Same 200 images measured twice per arm, paired by group, 2,000 resamples. All warning events retained.",15,GRAY)
    return p.finish()


def build(tag):
    assert tag=="TA11"
    src={}
    chart=draw(*inputs(src))
    out=f.BASE/"figures"/(tag+".svg")
    if out.exists():
        assert out.read_text()==chart
    else:
        out.write_text(chart)
    record=dict(command='"$PY" -B packed_plot.py '+tag,source=src,script=f.digest(Path(__file__)),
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
