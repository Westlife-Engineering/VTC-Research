"""D32a. Freeze paired first scores, decisions and original FIFO permutations."""
import csv
import numpy as np
from common import OUT,parent_file,product_rows,read_jsonl,save,sha
from scorecard import parents,read
from flow.simulate import P,PRODUCTS
from congestion.schedule import BASE,LOW,FIXED,eligible


def main():
    run,audit,seq=parents()[:3]
    info=read(audit)
    assert info["source"]==run and info["checks"]==15008
    index={r["id"]:(j,r["label"],int(r["tiny"])) for j,p in enumerate(P)
           for r in product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]}
    with parent_file(audit,"timing.csv").open() as stream:
        measured={v["arm"]:v for v in csv.DictReader(stream)}
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    arrays={}
    keys=None
    for k in (BASE,*FIXED):
        data=[r for r in logs if r["arm"]==k and r["phase"]!="warm"]
        ids=[(r["id"],r["phase"]) for r in data]
        if keys is None:
            keys=ids
            assert len(ids)==1012 and set(ids)=={(i,p) for i in index for p in ("forward","reverse")}
            assert sha(str(keys).encode())==read(seq)["inputs"]
        assert keys==ids
        for field in ("ms","flag"):
            arrays[k+"."+field]=np.array([r[field] for r in data])
        assert abs(arrays[k+".ms"].mean()-float(measured[k]["mean_ms"]))<1.e-10
        if k==BASE:
            for field in ("head","cut","required"):
                arrays[field]=np.array([r[field] for r in data])
    need=arrays["required"]
    assert np.array_equal(need,eligible(arrays["head"],arrays["cut"]))
    low=arrays["head"]>arrays["cut"]
    assert not np.any((low!=arrays[BASE+".flag"])&~need)
    p,y,t=np.array([index[k] for k,_ in keys]).T
    assert (y.sum(),t.sum(),need.sum())==(550,426,312)
    arrays.update(product=p,label=y,tiny=t,first=low)
    np.savez_compressed(OUT/"service.npz",**arrays)
    save("order.json",dict(keys=keys))
    mismatch=need&(arrays[LOW+".flag"]!=low)
    delta=need&(arrays[BASE+".flag"]!=low)
    save("summary.json",dict(run=run,audit=audit,seq=seq,n=len(keys),ids=sha(str(keys).encode()),
         mismatch=int(mismatch.sum()),changed=int(delta.sum()),need=int(need.sum()),arms=[BASE,*FIXED]))
if __name__=="__main__":
    main()
