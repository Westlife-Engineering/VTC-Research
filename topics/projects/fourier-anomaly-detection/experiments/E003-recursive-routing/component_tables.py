"""R34. Check the eight paths per mother, the shared dispatch and the final B substitution."""
from collections import Counter
from component_replay import ARMS, cells, g, old
from reference_tables import Export, summary, flow_checks


def main():
    e=Export("G34")
    g34=e.source("G34","summary.json")
    s=e.source("S34","summary.json")
    v=e.source("I34","summary.json")
    assert v["score"]=="S34" and v["verified_endpoints"]==6*len(s["design"]["pairs"])
    assert g34["parent_cells"]==122210 and g34["binary_checks"]==24442 and g34["new_forwards"]==0
    assert {k:cells(k) for k in g.PARENTS}==g34["cells"]
    assert Counter({a:sum(p["n"] for p in g34["paths"] if p["arm"]==a) for a in ARMS})=={a:12221 for a in ARMS}
    e.add("sources",g34["paths"])
    vals={(r["dataset"],r["arm"]):r["numerator"] for r in s["quality"]}
    pairs={(r["dataset"],r["candidate"],r["reference"]):r for r in s["pairs"]}
    historical={}
    for tag in ("S02","S05"):
        source=e.source(tag,"summary.json")
        for r in source["quality"]:
            key=r["dataset"],r["arm"]
            if key in vals:
                assert vals[key]==r["numerator"]
        for r in source["pairs"]:
            historical[r["dataset"],r["candidate"],r["reference"]]=(tag,r)
    rows=[]
    for name,base in g.PARENTS.items():
        for bits,a in sorted({**cells(name),"111B":f"b6_{name}_bin"}.items()):
            ref=base if bits!="111B" else cells(name)["111"]
            for d in ("VisA","MVTec"):
                nums=vals[d,a]
                row=dict(gate=name,mode=bits,arm=a,dataset=d,**{k:nums[k] for k in ("tiny_recall","recall","fpr")})
                row["reference"]=ref
                key=d,a,ref
                tag,p=("S34",pairs[key]) if key in pairs else historical.get(key,("self",None))
                assert (p is None)==(ref==a)
                row["comparison"]=tag
                row["failed"]=None if p is None else [k for k,o in p["guard"].items() if not o["point_pass"]]
                rows.append(row)
    e.add("endpoints",rows)
    e.add("pairwise",(summary(r) for r in s["pairs"] if r["dataset"]!="equal"))
    flow=flow_checks(e,"I34")
    for r in flow:
        for k in g.PARENTS:
            if r["candidate"]==f"b6_{k}_bin" and r["reference"]==cells(k)["111"]:
                # Recovered current B count is also the largest possible number of set changes.
                n=sum(z["n"] for z in g34["paths"] if z["arm"]==r["reference"] and
                      z["dataset"]==r["dataset"] and z["parent_action"]==old.SIDE
                      and z["role"]==("calibration" if r["size"]=="calibration" else "A"))
                assert int(r["set_change"])<=n
    e.end()


if __name__=="__main__":main()
