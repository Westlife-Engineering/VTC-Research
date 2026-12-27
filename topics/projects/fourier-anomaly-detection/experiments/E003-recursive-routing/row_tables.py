"""Compact D22 selection counts and R22/R24 changes against each exact gate parent."""
from collections import Counter,defaultdict
import csv
import sys
from control import E,get,sha,put
from study import path_for
from tables import output


def composition():
    src=path_for("D22","out/summary.json")
    d=get(src)
    out=E/"results/D22";out.mkdir(exist_ok=True)
    reports=[];totals=[]
    for f in d["fields"]:
        counts=Counter();z=0
        for p,v in d["products"].items():
            s=v["fields"][f]
            counts.update(s["shared"]);z+=v["n"]*576
            for m,t in s["methods"].items():
                assert sum(t["quadrants"])==t["count"]==v["n"]*576
                reports.append(dict(product=p,layer=f,mode=m,rows=t["count"],n=v["n"],bytes=t["bytes"],
                                    q0=t["quadrants"][0],q1=t["quadrants"][1],q2=t["quadrants"][2],
                                    q3=t["quadrants"][3],**s["shared"]))
        totals.append(dict(layer=f,cells=z,**dict(counts)))
    output(out,"composition",reports)
    output(out,"overlap",totals)
    put(out/"source.json",dict(run=src.parent.parent.name,source=sha(src),indices_bytes=d["indices_bytes"],
                               per_arm_bytes=d["per_arm_bytes"],tables={p.name:sha(p) for p in out.glob("*.csv")}))


def dispatch(tag):
    assert tag in ("G22","G24")
    src=path_for(tag,"out/dispatch.csv")
    folder=E/"results"/tag;folder.mkdir(exist_ok=True)
    result=defaultdict(Counter)
    with src.open() as f:
        for row in csv.DictReader(f):
            digits=["images","original_high","high","changed","to_high","to_low","abs_difference","witness_checked","cross_path","cross_fit","cross_query","joint_shift"]
            for size in ("all",row["size"]):
                k=tuple(row[x] for x in ("dataset","role","arm","parent"))+(size,)
                result[k].update({x:float(row[x]) if x in ("abs_difference","joint_shift") else int(row[x]) for x in digits if row.get(x)})
    data=[]
    for (dataset,role,arm,parent,size),c in sorted(result.items()):
        assert c["changed"]==c["to_high"]+c["to_low"] and c["images"]>0
        data.append(dict(dataset=dataset,role=role,arm=arm,parent=parent,size=size,**dict(c),
                         flip_pct=c["changed"]*100/c["images"],mean_abs=c["abs_difference"]/c["images"]))
    assert sum(r["images"] for r in data if r["size"]=="all")==12221*8
    output(folder,"dispatch",data)
    put(folder/"source.json",dict(run=src.parent.parent.name,source=sha(src),table=sha(folder/"dispatch.csv")))


if __name__=="__main__":
    for tag in sys.argv[1:]:
        if tag=="D22":composition()
        else:dispatch(tag)
