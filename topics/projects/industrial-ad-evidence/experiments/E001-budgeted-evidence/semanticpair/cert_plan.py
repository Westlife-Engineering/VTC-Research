"""C15a. Freeze all positions under new dense objectives before revealing masks."""
import json
import numpy as np
from common import OUT,save,expired,parent_file,read_jsonl,sha
from scorecard import parents,read
from smalltower.score import load,TAPS
from phasegrid.score import split
from evidence.verify import groups
from semanticpair.score_box import P
from semanticpair.cert import BASE,SIDE,MARGIN,N,oracle


def original(curve,p,side=784):
    rows,h,g,refs=groups(p)
    job=curve["index"][p][str(side)]
    cfg=read(job,"design.json")
    assert cfg["ids"]==[r["id"] for r in rows+h] and cfg["refs"]==[r["id"] for r in refs]
    a=load(job,"half",side)[:len(rows),TAPS.index(12)]
    def raster(mode):
        x=split(a[:,cfg["support"].index(mode)],side)
        return x.reshape(len(rows),side//14,side//14)
    d=raster("global")
    fit=float(np.median(np.median(d[:16].astype(float),axis=(1,2))))
    return rows,refs,d,raster("local"),fit


def main():
    ds,source=parents()[:2]
    curve=read(ds)
    old={v["id"]:v for v in read_jsonl(parent_file(source,"predictions.jsonl"))}
    fits={}
    n=0
    with (OUT/"predictions.jsonl").open("x") as f:
        for p in P:
            expired()
            rows,_,x,coarse,fit=original(curve,p)
            fits[p]=fit
            for i,row in enumerate(rows[16:],16):
                assert row["role"]=="dev"
                uid=row["id"]
                prior=old.pop(uid)
                raw=prior["maps"]["D784"]
                d=x[i]
                assert sha(d.tobytes())==raw["sha"]
                u=coarse[i].astype(float)+MARGIN
                pred={mode:oracle(d,u,mode,fit) for mode in BASE}
                assert prior["arms"][str(SIDE)]["D784"]["rect"]["AD"]==pred["median"]["rect"]
                assert all(all(a[j]==raw[j] for j in ("positions","score")) for a in pred.values())
                print(json.dumps(dict(product=p,id=uid,alert=raw["alert"],pred=pred),allow_nan=False),file=f)
                n+=1
            print(p,n,flush=True)
    assert not old and n==506
    save("summary.json",dict(curve=ds,source=source,n=n,fit=fits,modes=BASE,margin=MARGIN,side=SIDE,
        note="Ideal work using the dense threshold to forecast a descending-bound schedule. No measured latency."))

if __name__=="__main__":
    main()
