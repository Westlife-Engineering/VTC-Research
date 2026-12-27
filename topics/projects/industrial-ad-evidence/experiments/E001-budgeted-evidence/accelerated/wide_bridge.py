"""Same-item repeated full-path controls. Keep device UUIDs and direction changes explicit."""
import numpy as np
from common import parent_file,read_jsonl,save
from scorecard import parents,read,table
from accelerated.verify import PRODUCT_ORDER,dev,exclusive
from accelerated.wide_run import design


def select(verified):
    audit=read(verified)
    roster=design(audit["cohort"])["full"]
    shared=set(roster)&set(design("c")["full"])
    by={}; hardware={}
    for run in audit["runs"]:
        uuid,_=exclusive(run)
        for p in read(run)["products"]:
            assert p not in hardware
            hardware[p]=uuid
        entries=read_jsonl(parent_file(run,"latency.jsonl"))
        for e in entries:
            if e["width"]!="full" or e["phase"]=="warm" or e["label"] not in shared:
                continue
            ix=e["id"],e["phase"],e["label"]
            assert ix not in by
            by[ix]=e
    assert len(by)==len(shared)*1012
    return by,hardware


def main():
    b,c=parents()[:2]
    first,bgpu=select(b)
    second,cgpu=select(c)
    assert set(first)==set(second)
    paired=[]
    for p in PRODUCT_ORDER:
        rows=dev(p)
        for name in design("c")["full"]:
            timings=[]
            for q in rows:
                t=[]
                for phase in ("forward","reverse"):
                    ix=q["id"],phase,name
                    a=first[ix]
                    z=second[ix]
                    for k in ("z","raw","depth","threshold","alert","product","index"):
                        assert a[k]==z[k]
                    t.append((a["ms"],z["ms"]))
                timings.append(t)
            base,repeat=np.moveaxis(np.array(timings),2,0)
            gap=repeat-base
            paired.append(dict(product=p,arm=name,n=len(rows),gpu_b=bgpu[p],gpu_c=cgpu[p],same=bgpu[p]==cgpu[p],
                               mean_b=base.mean(),mean_c=repeat.mean(),delta=gap.mean(),
                               forward=gap[:,0].mean(),reverse=gap[:,1].mean(),
                               p95_b=np.percentile(base,95),p95_c=np.percentile(repeat,95),
                               p95=np.percentile(repeat,95)-np.percentile(base,95)))
    table("bridge.csv",paired)
    save("summary.json",dict(b=b,c=c,calls=len(first),products=len(PRODUCT_ORDER),same=bgpu==cgpu))


if __name__=="__main__":
    main()
